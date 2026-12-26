use std::collections::BTreeMap;
use std::fs::{File, Permissions, metadata};
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::Result;
use rusqlite::{Connection, ErrorCode, TransactionBehavior};

use crate::ansi;
use crate::db::read_scalar;
use crate::error::RecallError;
use crate::parser::{self, Source};

pub(crate) fn session_label(automated: bool) -> &'static str {
    if automated {
        "automated"
    } else {
        "interactive"
    }
}

const AUTOMATED_MARKERS: &[&str] = &[
    "<command-message>",
    "<user_action>",
    "<local-command-stdout>",
    "<local-command-caveat>",
    "<bash-input>",
    "[Request interrupted by user",
    "This session is being continued",
];

pub(crate) fn is_automated(first_turn: &str, automated_origin: bool) -> bool {
    let head = first_turn.trim_start();
    automated_origin
        || AUTOMATED_MARKERS
            .iter()
            .any(|marker| head.starts_with(marker))
}

pub(crate) struct ClassifyOutcome {
    pub(crate) session_id: String,
    pub(crate) automated: bool,
    pub(crate) excerpt: String,
}

fn read_classification_origin(
    file: File,
    path: &Path,
    source: Option<Source>,
    session_id: &str,
) -> Result<bool, &'static str> {
    let source = source.ok_or("unknown source")?;
    let parsed = parser::parse_log(path, source, Some(file))
        .map_err(|_| "read failure")?
        .ok_or("invalid format")?;
    if parsed.metadata.session_id != session_id || parsed.origin.identity_conflict {
        return Err("session ID mismatch");
    }
    if !parsed.diagnostics.is_empty() || !parsed.origin.has_records {
        return Err("invalid format");
    }
    Ok(parsed.origin.automated())
}

#[derive(PartialEq, Eq)]
struct FileStamp {
    device: u64,
    inode: u64,
    size: u64,
    modified: SystemTime,
    permissions: Permissions,
}

#[derive(PartialEq, Eq)]
struct FileState {
    stamp: Result<FileStamp, &'static str>,
    readable: bool,
}

fn open_classification_file(path: &Path) -> (FileState, Result<File, &'static str>) {
    let stamp = metadata(path)
        .map_err(|error| match error.kind() {
            io::ErrorKind::NotFound => "missing file",
            _ => "read failure",
        })
        .and_then(|meta| {
            if !meta.is_file() {
                return Err("not a regular file");
            }
            let modified = meta.modified().map_err(|_| "read failure")?;
            Ok(FileStamp {
                device: meta.dev(),
                inode: meta.ino(),
                size: meta.len(),
                modified,
                permissions: meta.permissions(),
            })
        });
    let file = stamp
        .as_ref()
        .map_err(|&reason| reason)
        .and_then(|_| File::open(path).map_err(|_| "read failure"));
    let state = FileState {
        stamp,
        readable: file.is_ok(),
    };
    (state, file)
}

#[derive(Clone, Copy)]
enum ClassifyPhase<'a> {
    Snapshot,
    BeforeRead,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "tests observe the open file before retry")
    )]
    AfterRead(&'a str, Result<bool, &'static str>),
    Prepared,
    Updated,
    Retry,
}

pub(crate) fn reclassify_sessions(
    conn: &mut Connection,
    all: bool,
    dry_run: bool,
) -> Result<(Vec<ClassifyOutcome>, Vec<String>)> {
    reclassify_sessions_observed(conn, all, dry_run, |_| {})
}

type ClassifyRow = (Option<Source>, PathBuf, bool, ClassifyOutcome);

fn read_classify_rows(conn: &Connection, all: bool, dry_run: bool) -> Result<Vec<ClassifyRow>> {
    let mut stmt = conn.prepare(
        "WITH first_turn AS (SELECT session_id, text, MIN(rowid) FROM messages WHERE role = 'user' GROUP BY session_id) \
         SELECT s.session_id, s.source, s.file_path, s.session_type, m.text \
         FROM sessions s LEFT JOIN first_turn m ON m.session_id = s.session_id \
         WHERE (?1 OR s.session_type IS NULL) AND s.file_path NOT GLOB 'import:*' ORDER BY s.session_id",
    ).map_err(|error| {
        if dry_run {
            anyhow::Error::from(RecallError::DataError(format!(
                "cannot read database structure for classify --dry-run: {error}; \
                 run `recall rebuild` to restore the required schema, then retry"
            )))
        } else {
            error.into()
        }
    })?;
    let rows = stmt.query_map([all], |row| {
        let session_id = row.get(0)?;
        let text = |col| row.get::<_, Option<String>>(col);
        let source = text(1)?.as_deref().and_then(Source::from_db);
        let path = PathBuf::from(text(2)?.unwrap_or_default());
        let labeled = text(3)?.is_some();
        let first_turn = text(4)?.unwrap_or_default();
        let outcome = ClassifyOutcome {
            session_id,
            automated: is_automated(&first_turn, false),
            excerpt: if dry_run {
                ansi::strip_control_chars(&first_turn)
                    .trim_start()
                    .chars()
                    .take(80)
                    .map(|c| if c == '\n' { ' ' } else { c })
                    .collect()
            } else {
                String::new()
            },
        };
        Ok((source, path, labeled, outcome))
    })?;

    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

fn reclassify_sessions_observed(
    conn: &mut Connection,
    all: bool,
    dry_run: bool,
    mut observe: impl FnMut(ClassifyPhase),
) -> Result<(Vec<ClassifyOutcome>, Vec<String>)> {
    'attempt: for _ in 0..3 {
        let version: i64 = read_scalar(conn, "PRAGMA main.data_version", [])?;
        let rows = read_classify_rows(conn, all, dry_run)?;
        observe(ClassifyPhase::Snapshot);
        let mut outcomes = Vec::new();
        let mut files = Vec::new();
        let mut unavailable = BTreeMap::<&str, usize>::new();
        for (source, path, already_labeled, mut outcome) in rows {
            let (before, file) = open_classification_file(&path);
            let origin = file.and_then(|file| {
                observe(ClassifyPhase::BeforeRead);
                let origin = read_classification_origin(file, &path, source, &outcome.session_id);
                observe(ClassifyPhase::AfterRead(&outcome.session_id, origin));
                origin
            });
            if before.readable && before != open_classification_file(&path).0 {
                observe(ClassifyPhase::Retry);
                continue 'attempt;
            }
            if !dry_run {
                files.push((path, before));
            }
            match origin {
                Ok(automated_origin) => outcome.automated |= automated_origin,
                Err(reason) => {
                    *unavailable.entry(reason).or_default() += 1;
                    if already_labeled {
                        continue;
                    }
                }
            }
            outcomes.push(outcome);
        }
        observe(ClassifyPhase::Prepared);
        if !dry_run {
            let tx = match conn.transaction_with_behavior(TransactionBehavior::Immediate) {
                Ok(tx) => tx,
                Err(error) if error.sqlite_error_code() == Some(ErrorCode::DatabaseBusy) => {
                    observe(ClassifyPhase::Retry);
                    continue 'attempt;
                }
                Err(error) => return Err(error.into()),
            };
            let current: i64 = read_scalar(&tx, "PRAGMA main.data_version", [])?;
            if current != version
                || files
                    .iter()
                    .any(|(path, state)| open_classification_file(path).0 != *state)
            {
                tx.rollback()?;
                observe(ClassifyPhase::Retry);
                continue 'attempt;
            }
            {
                let mut update = tx.prepare("UPDATE sessions SET session_type = ?2 WHERE session_id = ?1 AND session_type IS NOT ?2")?;
                for o in &outcomes {
                    update.execute(rusqlite::params![o.session_id, session_label(o.automated)])?;
                    observe(ClassifyPhase::Updated);
                }
            }
            tx.commit()?;
        }
        let warnings = unavailable.into_iter().map(|(reason,count)| format!(
            "provenance unavailable ({reason}): {count} session(s); existing labels retained, unclassified rows use first-turn fallback"
        )).collect();
        return Ok((outcomes, warnings));
    }
    Err(RecallError::TempFailure(
        "classification inputs kept changing or the database writer remained busy after 3 attempts; no classification changes applied; rerun `recall classify` with the same options".to_owned()
    ).into())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod integration_tests;

#[cfg(test)]
mod reclassification_tests;
