mod chunk_state;
mod chunker;
mod chunks;
mod diagnostics;
mod read_ahead;
mod scan;
pub(crate) mod transfer;

#[cfg(test)]
pub(crate) use chunks::index_chunks;
use chunks::{index_chunks_observed, reconcile_chunks};
pub use diagnostics::FileParseDiagnostics;
use diagnostics::{
    cleanup_parse_diagnostics, load_parse_diagnostics, save_line_diagnostics, save_read_error,
};
use read_ahead::read_ahead;
#[cfg(test)]
pub(crate) use scan::SkippedReason;
pub(crate) use scan::SkippedRoot;
use scan::{LogPresence, ScanCoverage, collect_sources};

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use std::{fs, iter, thread};

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior};
use tracing::info;

use crate::classify::{is_automated, session_label};
use crate::db::{
    ChunkRemoval, EMPTY_MESSAGE_RANGE, chunk_pending, execute_rows, read_rows, read_scalar,
};
use crate::index_observer::Observer;
use crate::parser::{Message, ParseResult, Role, Source, parse_log};

struct SessionEntry {
    session_id: String,
    source: Option<Source>,
    stored_stamp: Option<(f64, u64)>,
    chunks_indexed: Option<i64>,
    read_error: bool,
}

impl SessionEntry {
    fn is_current(&self, stamp: FileStamp) -> bool {
        !self.read_error
            && chunk_state::parser_is_current(self.chunks_indexed)
            && self.stored_stamp.is_some_and(|(mtime, size)| {
                size == stamp.size
                    && stamp
                        .mtime_secs()
                        .is_some_and(|new| (mtime - new).abs() < 0.001)
            })
    }
}

pub struct IndexStats {
    pub(crate) bulk_run: bool,
    pub indexed: usize,
    pub unresolved_files: usize,
    pub total_sessions: usize,
    pub elapsed_secs: f64,
    pub skipped_roots: Vec<SkippedRoot>,
    pub preserved_embedded: usize,
}

#[derive(Default)]
struct ReuseStats {
    matched: usize,
    embedded: usize,
    created: usize,
    removed: usize,
    seconds: f64,
}

enum IndexOutcome {
    Indexed,
    Unchanged,
    Empty,
    Failed,
    Preserved(String),
}

struct IndexContext<'a> {
    tx: &'a Transaction<'a>,
    existing: &'a HashMap<String, SessionEntry>,
    force: bool,
    embed_capable: bool,
}

impl IndexContext<'_> {
    fn preserves(&self, session: &str) -> Result<bool> {
        Ok(!self.embed_capable
            && self
                .tx
                .prepare_cached(concat!(
                    "SELECT 1 FROM qa_chunks WHERE session_id = ?1 AND NOT ",
                    chunk_pending!()
                ))?
                .exists([session])?)
    }
}

pub(crate) struct IndexOptions {
    pub force: bool,
    pub claude_dir: PathBuf,
    pub codex_dir: PathBuf,
    pub codex_archived_dir: Option<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    mtime: Option<SystemTime>,
    size: u64,
}

impl FileStamp {
    fn mtime_secs(self) -> Option<f64> {
        self.mtime?
            .duration_since(UNIX_EPOCH)
            .ok()
            .map(|d| d.as_secs_f64())
    }
}

fn resolve_file_stamp(fpath: &Path) -> Option<FileStamp> {
    let meta = fs::metadata(fpath).ok()?;
    Some(FileStamp {
        mtime: meta.modified().ok(),
        size: meta.len(),
    })
}

fn matching_prefix(
    tx: &Transaction,
    session_id: &str,
    (lo, hi): (i64, i64),
    messages: &[Message],
) -> Result<Vec<i64>> {
    let last: Option<i64> = tx
        .prepare_cached("SELECT max(rowid) FROM messages")?
        .query_row([], |row| row.get(0))?;
    let Some(last) = last else {
        return Ok(Vec::new());
    };
    if last.abs_diff(lo) >= 2 * messages.len() as u64
        || last.checked_add(messages.len() as i64).is_none()
    {
        return Ok(Vec::new());
    }
    let mut stmt = tx.prepare_cached(
        "SELECT rowid, role, text FROM messages WHERE rowid >= ?1 AND session_id = ?2 ORDER BY rowid",
    )?;
    let mut rows = stmt.query((lo, session_id))?;
    let mut ids = Vec::new();
    while let Some(row) = rows.next()? {
        let id: i64 = row.get(0)?;
        let Some(msg) = messages.get(ids.len()) else {
            return Ok(Vec::new());
        };
        if id > hi
            || row.get_ref(1)?.as_str().ok() != Some(msg.role.as_str())
            || row.get_ref(2)?.as_str().ok() != Some(msg.text.as_str())
        {
            return Ok(Vec::new());
        }
        ids.push(id);
    }
    Ok(ids)
}

enum SessionChange<'a> {
    RemoveOwnedBy(&'a str),
    Replace(Option<&'a [Message]>),
}

impl SessionChange<'_> {
    fn prepare(self, tx: &Transaction, session_id: &str) -> Result<Vec<i64>> {
        let (owner, parsed) = match self {
            Self::RemoveOwnedBy(path) => (Some(path), None),
            Self::Replace(messages) => (None, messages),
        };
        let stored: Option<(Option<i64>, Option<i64>)> = tx
            .prepare_cached(
                "SELECT message_rowid_lo, message_rowid_hi FROM sessions
             WHERE session_id = ?1 AND (?2 IS NULL OR file_path = ?2)",
            )?
            .query_row(rusqlite::params![session_id, owner], |row| row.try_into())
            .optional()?;
        let mut retained = Vec::new();
        if let Some((lo, hi)) = stored {
            let bounds = lo.zip(hi).unwrap_or((i64::MIN, i64::MAX));
            if let (Some(messages), Some(range)) = (parsed, lo.zip(hi)) {
                retained = matching_prefix(tx, session_id, range, messages)?;
            }
            if retained.is_empty() {
                tx.prepare_cached(
                    "DELETE FROM messages WHERE rowid BETWEEN ?1 AND ?2 AND session_id = ?3",
                )?
                .execute((bounds.0, bounds.1, session_id))?;
            }
        } else if owner.is_some() {
            return Ok(retained);
        }
        if parsed.is_none() {
            ChunkRemoval::Session(session_id).execute(tx)?;
        }
        tx.execute(
            "DELETE FROM session_files WHERE session_id = ?",
            [session_id],
        )?;
        if owner.is_some() {
            tx.execute("DELETE FROM sessions WHERE session_id = ?", [session_id])?;
        }
        Ok(retained)
    }
}

fn insert_session_files(tx: &Transaction, session_id: &str, paths: &[String]) -> Result<()> {
    let mut stmt =
        tx.prepare_cached("INSERT INTO session_files (session_id, path) VALUES (?1, ?2)")?;
    execute_rows(&mut stmt, paths.iter().map(|path| (session_id, path)))
}

fn upsert_session(
    ctx: &IndexContext,
    fpath_str: &str,
    previous: Option<&SessionEntry>,
    stamp: Option<FileStamp>,
    parsed: ParseResult,
    stats: &mut ReuseStats,
) -> Result<()> {
    let meta = &parsed.metadata;
    let session_id = &meta.session_id;
    let reuse = !ctx.force && chunk_state::has_current_chunks(ctx.tx, session_id)?;
    if let Some(entry) = previous
        && entry.session_id != *session_id
    {
        SessionChange::RemoveOwnedBy(fpath_str).prepare(ctx.tx, &entry.session_id)?;
    }
    store_session(ctx.tx, stamp, parsed, reuse, stats)
}

fn store_session(
    tx: &Transaction,
    stamp: Option<FileStamp>,
    parsed: ParseResult,
    reuse: bool,
    stats: &mut ReuseStats,
) -> Result<()> {
    let meta = &parsed.metadata;
    let session_id = &meta.session_id;
    let mut retained = SessionChange::Replace(reuse.then_some(&parsed.messages))
        .prepare(tx, session_id)?
        .into_iter();

    let session_type = session_label(is_automated(
        parsed
            .messages
            .iter()
            .find(|m| matches!(m.role, Role::User))
            .map(|m| m.text.as_str())
            .unwrap_or(""),
        parsed.origin.automated(),
    ));

    let mut msg_stmt =
        tx.prepare_cached("INSERT INTO messages (session_id, role, text) VALUES (?1, ?2, ?3)")?;
    let mut messages = Vec::with_capacity(if reuse { parsed.messages.len() } else { 0 });
    let mut rowids: Option<(i64, i64)> = None;
    for msg in parsed.messages {
        let rowid = if let Some(id) = retained.next() {
            id
        } else {
            msg_stmt.execute(rusqlite::params![session_id, msg.role.as_str(), msg.text])?;
            tx.last_insert_rowid()
        };
        rowids = Some(rowids.map_or((rowid, rowid), |(lo, hi)| (lo.min(rowid), hi.max(rowid))));
        if reuse {
            messages.push((rowid, msg));
        }
    }
    let (lo, hi) = rowids.unwrap_or(EMPTY_MESSAGE_RANGE);
    tx.prepare_cached(
        "INSERT OR REPLACE INTO sessions (
                session_id, source, file_path, project, slug, timestamp, mtime, session_type,
                file_size, chunks_indexed, message_rowid_lo, message_rowid_hi
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
    )?
    .execute(rusqlite::params![
        session_id,
        meta.source.as_str(),
        meta.file_path,
        meta.project,
        meta.slug,
        meta.timestamp,
        stamp.and_then(FileStamp::mtime_secs),
        session_type,
        stamp.and_then(|s| i64::try_from(s.size).ok()),
        chunk_state::PARSED_WITH_CHUNKS_PENDING,
        lo,
        hi,
    ])?;
    if reuse {
        reconcile_chunks(tx, session_id, &messages, meta.timestamp, stats)?;
    }
    insert_session_files(tx, session_id, &parsed.scanned_files)
}

enum LogRead {
    Unreadable,
    Unchanged,
    Parsed {
        result: Box<Result<Option<ParseResult>>>,
        stable_stamp: Option<FileStamp>,
    },
}

fn read_log(
    existing: &HashMap<String, SessionEntry>,
    force: bool,
    fpath: &Path,
    parse: impl FnOnce() -> Result<Option<ParseResult>>,
) -> LogRead {
    let (Some(fpath_str), Some(before)) = (fpath.to_str(), resolve_file_stamp(fpath)) else {
        return LogRead::Unreadable;
    };
    if !force
        && existing
            .get(fpath_str)
            .is_some_and(|entry| entry.is_current(before))
    {
        return LogRead::Unchanged;
    }
    let result = Box::new(parse());
    LogRead::Parsed {
        result,
        stable_stamp: (resolve_file_stamp(fpath) == Some(before)).then_some(before),
    }
}

fn index_log(
    ctx: &IndexContext,
    fpath: &Path,
    source: Source,
    stats: &mut ReuseStats,
    read: LogRead,
) -> Result<IndexOutcome> {
    let (result, stable_stamp) = match read {
        LogRead::Unreadable => {
            save_read_error(ctx.tx, fpath, source)?;
            return Ok(IndexOutcome::Failed);
        }
        LogRead::Unchanged => return Ok(IndexOutcome::Unchanged),
        LogRead::Parsed {
            result,
            stable_stamp,
        } => (result, stable_stamp),
    };
    let fpath_str = fpath.to_str().context("parsed log path is not UTF-8")?;
    let previous = ctx.existing.get(fpath_str);
    if let Some(entry) = previous
        && ctx.preserves(&entry.session_id)?
    {
        return Ok(IndexOutcome::Preserved(entry.session_id.clone()));
    }

    let mut parsed = match *result {
        Ok(Some(parsed)) => parsed,
        Ok(None) => return Ok(IndexOutcome::Empty),
        Err(_) => {
            save_read_error(ctx.tx, fpath, source)?;
            return Ok(IndexOutcome::Failed);
        }
    };
    save_line_diagnostics(ctx.tx, fpath, source, parsed.diagnostics)?;

    if parsed.messages.is_empty() {
        if !parsed.diagnostics.is_empty() {
            return Ok(IndexOutcome::Failed);
        }
        let Some(entry) = previous else {
            return Ok(IndexOutcome::Empty);
        };
        if parsed.origin.has_records && parsed.metadata.session_id != entry.session_id {
            return Ok(IndexOutcome::Failed);
        }
        if !ctx
            .tx
            .prepare_cached("SELECT 1 FROM sessions WHERE session_id = ?1 AND file_path = ?2")?
            .exists([entry.session_id.as_str(), fpath_str])?
        {
            return Ok(IndexOutcome::Empty);
        }
        parsed.metadata.session_id.clone_from(&entry.session_id);
    }

    if transfer::protect_import(ctx.tx, &mut parsed)? {
        return Ok(IndexOutcome::Unchanged);
    }
    if ctx.preserves(&parsed.metadata.session_id)? {
        return Ok(IndexOutcome::Preserved(parsed.metadata.session_id));
    }

    upsert_session(ctx, fpath_str, previous, stable_stamp, parsed, stats)?;
    Ok(IndexOutcome::Indexed)
}

fn index_all(
    ctx: &IndexContext,
    sources: &[scan::LogInput],
    observer: &Observer,
) -> Result<(ReuseStats, HashSet<String>)> {
    let mut stage = observer.stage("parse_fts");
    let mut reuse = ReuseStats::default();
    let mut preserved = HashSet::new();
    const FILE_COUNTS: [(&str, usize); 5] = [
        ("files_updated", 0),
        ("files_unchanged", 0),
        ("files_empty", 0),
        ("files_failed", 0),
        ("files_deferred", 0),
    ];

    let (existing, force) = (ctx.existing, ctx.force);
    let parsing = Mutex::new(Duration::ZERO);
    let mut parse_wait = Duration::ZERO;
    let read = |(fpath, source): &scan::LogInput| {
        read_log(existing, force, fpath, || {
            let start = Instant::now();
            let parsed = parse_log(fpath, *source, None);
            *parsing.lock().unwrap() += start.elapsed();
            parsed
        })
    };
    let outcome = thread::scope(|scope| -> Result<()> {
        let mut parsed = read_ahead(scope, sources, &read);
        let logs = iter::from_fn(|| {
            let waiting = Instant::now();
            let log = parsed.next();
            parse_wait += waiting.elapsed();
            log
        });
        for (position, ((fpath, source), log)) in sources.iter().zip(logs).enumerate() {
            let key = match index_log(ctx, fpath, *source, &mut reuse, log)? {
                IndexOutcome::Indexed => "files_updated",
                IndexOutcome::Unchanged => "files_unchanged",
                IndexOutcome::Empty => "files_empty",
                IndexOutcome::Failed => "files_failed",
                IndexOutcome::Preserved(session_id) => {
                    preserved.insert(session_id);
                    "files_deferred"
                }
            };
            if position == 0 {
                observer.set_counts(FILE_COUNTS);
            }
            observer.add_count(key, 1);
            observer.set_counts([("files_remaining", sources.len() - position - 1)]);
            stage.progress(position + 1, sources.len());
        }
        Ok(())
    });
    observer.add_seconds("parse_wait", parse_wait.as_secs_f64());
    observer.add_seconds("parse", parsing.into_inner().unwrap().as_secs_f64());
    outcome?;

    stage.finish("processed; awaiting FTS transaction commit");
    if sources.is_empty() {
        observer.set_counts(FILE_COUNTS);
    }
    Ok((reuse, preserved))
}

pub(crate) const BULK_RUN_MIN_FILES: usize = 500;

fn data_version(conn: &Connection) -> rusqlite::Result<i64> {
    read_scalar(conn, "PRAGMA main.data_version", [])
}

fn enumerate(opts: &IndexOptions, observer: &Observer) -> ScanCoverage {
    let enumeration = observer.stage("enumeration");
    let scan = collect_sources(opts);
    let files = scan.inputs.len();
    observer.set_counts([
        ("files_discovered", files),
        ("files_remaining", files),
        ("files_updated_committed", 0),
    ]);
    enumeration.finish("complete; unavailable roots reported separately");
    info!(count = files, "Found source files");
    scan
}

pub(crate) fn index_from_dirs_observed(
    conn: &mut Connection,
    opts: &IndexOptions,
    embed_capable: impl FnOnce() -> bool,
    observer: &Observer,
) -> Result<IndexStats> {
    let start = Instant::now();

    let version = data_version(conn)?;
    let mut scan = enumerate(opts, observer);
    let embed_capable = embed_capable();

    let fts = observer.stage("fts_transaction");
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .context("Failed to begin transaction")?;
    if data_version(&tx)? != version {
        scan = enumerate(opts, observer);
    }

    let preparation = observer.stage("index_prepare");
    let existing = load_existing_sessions(&tx)?;
    preparation.finish("complete");

    tx.execute(
        "INSERT INTO messages(messages, rank) VALUES('automerge', 0)",
        [],
    )?;

    let ctx = IndexContext {
        tx: &tx,
        existing: &existing,
        force: opts.force,
        embed_capable,
    };
    let (reuse, preserved) = index_all(&ctx, &scan.inputs, observer)?;
    let skipped_roots = reconcile_unseen_sessions(&tx, &existing, &scan, &preserved)?;
    let unresolved_files = cleanup_parse_diagnostics(&tx, &scan)?;
    tx.commit().context("Failed to commit transaction")?;

    let indexed = observer.recorded_count("files_updated");
    observer.set_counts([
        ("files_updated_committed", indexed),
        ("chunks_matched_committed", reuse.matched),
        ("embeddings_reused_committed", reuse.embedded),
        ("chunks_reconciled_created_committed", reuse.created),
        ("chunks_removed_committed", reuse.removed),
    ]);
    observer.add_seconds("chunk_reconciliation", reuse.seconds);
    fts.finish("committed");
    observer.add_seconds(
        "fts_excluding_parse",
        (observer.seconds("fts_transaction") - observer.seconds("parse_wait")).max(0.0),
    );
    let optimize = observer.stage("fts_finalize");
    let bulk_run = opts.force || indexed >= BULK_RUN_MIN_FILES;
    if bulk_run {
        conn.execute("INSERT INTO messages(messages) VALUES('optimize')", [])?;
    }
    conn.execute(
        "INSERT INTO messages(messages, rank) VALUES('automerge', 4)",
        [],
    )?;
    optimize.finish("complete");

    Ok(IndexStats {
        bulk_run,
        indexed,
        unresolved_files,
        total_sessions: read_scalar::<i64>(conn, "SELECT COUNT(*) FROM sessions", [])?
            .try_into()?,
        elapsed_secs: start.elapsed().as_secs_f64(),
        skipped_roots,
        preserved_embedded: preserved.len(),
    })
}

pub(crate) fn settle(
    conn: &mut Connection,
    observer: &Observer,
) -> Result<(usize, Vec<FileParseDiagnostics>)> {
    let chunk_stats = index_chunks_observed(conn, observer)?;
    Ok((chunk_stats.chunks_created, load_parse_diagnostics(conn)?))
}

fn reconcile_unseen_sessions(
    tx: &Transaction,
    existing: &HashMap<String, SessionEntry>,
    scan: &ScanCoverage,
    deferred: &HashSet<String>,
) -> Result<Vec<SkippedRoot>> {
    let mut unverified = HashMap::<Source, usize>::new();
    for (path, entry) in existing {
        let Some(source) = entry.source else { continue };
        match scan.presence(source, Path::new(path)) {
            LogPresence::ConfirmedMissing if !deferred.contains(&entry.session_id) => {
                SessionChange::RemoveOwnedBy(path).prepare(tx, &entry.session_id)?;
            }
            LogPresence::Unverified => *unverified.entry(source).or_default() += 1,
            _ => {}
        }
    }
    Ok(scan.skipped_roots(&unverified))
}

fn load_existing_sessions(conn: &Connection) -> Result<HashMap<String, SessionEntry>> {
    Ok(read_rows(
        conn,
        "SELECT s.file_path, s.session_id, s.source, s.mtime, s.file_size, s.chunks_indexed,
                d.read_error IS 1
         FROM sessions s LEFT JOIN parse_diagnostics d ON d.file_path = s.file_path WHERE s.file_path NOT GLOB 'import:*'",
        [],
        |row| {
            let source: String = row.get(2)?;
            let size = row
                .get::<_, Option<i64>>(4)?
                .and_then(|n| n.try_into().ok());
            Ok((
                row.get(0)?,
                SessionEntry {
                    session_id: row.get(1)?,
                    source: Source::from_db(&source),
                    stored_stamp: row.get::<_, Option<f64>>(3)?.zip(size),
                    chunks_indexed: row.get(5)?,
                    read_error: row.get(6)?,
                },
            ))
        },
    )?)
}

#[cfg(test)]
mod tests;
