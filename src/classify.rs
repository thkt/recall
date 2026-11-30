use std::collections::BTreeMap;
use std::fs::{File, Permissions, metadata};
use std::io;
use std::path::Path;
use std::time::SystemTime;

use anyhow::Result;
use rusqlite::{Connection, ErrorCode, TransactionBehavior};

use crate::ansi;
use crate::error::RecallError;
use crate::parser::{self, Source};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionType {
    Interactive,
    Automated,
}

impl SessionType {
    pub fn as_str(self) -> &'static str {
        match self {
            SessionType::Interactive => "interactive",
            SessionType::Automated => "automated",
        }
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

pub fn classify_session(first_turn: &str, automated_origin: bool) -> SessionType {
    let head = first_turn.trim_start();
    if automated_origin
        || AUTOMATED_MARKERS
            .iter()
            .any(|marker| head.starts_with(marker))
    {
        SessionType::Automated
    } else {
        SessionType::Interactive
    }
}

pub(crate) struct ClassifyOutcome {
    pub(crate) session_id: String,
    pub(crate) session_type: SessionType,
    pub(crate) excerpt: String,
}

fn read_classification_origin(
    file: File,
    path: &str,
    source: &str,
    session_id: &str,
) -> Result<bool, &'static str> {
    let source = Source::from_db(source).ok_or("unknown source")?;
    let parsed = parser::parse_classification(file, Path::new(path), source)
        .map_err(|_| "read failure")?
        .ok_or("invalid format")?;
    if parsed.session_id != session_id || parsed.origin.identity_conflict {
        return Err("session ID mismatch");
    }
    if !parsed.diagnostics.is_empty() || !parsed.origin.has_records {
        return Err("invalid format");
    }
    Ok(parsed.origin.automated())
}

#[derive(PartialEq, Eq)]
struct FileState {
    stamp: Result<(u64, SystemTime, Permissions), &'static str>,
    readable: bool,
}

fn open_classification_file(path: &str) -> (FileState, Result<File, &'static str>) {
    let stamp = (|| {
        let meta = metadata(path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                "missing file"
            } else {
                "read failure"
            }
        })?;
        if !meta.is_file() {
            return Err("not a regular file");
        }
        Ok((
            meta.len(),
            meta.modified().map_err(|_| "read failure")?,
            meta.permissions(),
        ))
    })();
    let file = match &stamp {
        Ok(_) => File::open(path).map_err(|_| "read failure"),
        Err(reason) => Err(*reason),
    };
    let state = FileState {
        stamp,
        readable: file.is_ok(),
    };
    (state, file)
}

#[derive(Clone, Copy)]
enum ClassifyPhase {
    Snapshot,
    Prepared,
    Updated,
    Retry,
}

pub(crate) fn reclassify_sessions(
    conn: &mut Connection,
    all: bool,
    dry_run: bool,
) -> Result<Vec<ClassifyOutcome>> {
    reclassify_sessions_observed(conn, all, dry_run, read_classification_origin, |_| {})
}

type ClassifyRow = (String, String, String, Option<String>, Option<String>);

fn read_classify_rows(conn: &Connection, all: bool, dry_run: bool) -> Result<Vec<ClassifyRow>> {
    let mut stmt = conn.prepare(
        "WITH first_turn AS (SELECT session_id, text, MIN(rowid) FROM messages WHERE role = 'user' GROUP BY session_id) \
         SELECT s.session_id, s.source, s.file_path, s.session_type, m.text \
         FROM sessions s LEFT JOIN first_turn m ON m.session_id = s.session_id \
         WHERE ?1 OR s.session_type IS NULL ORDER BY s.session_id",
    ).map_err(|error| {
        if dry_run {
            anyhow::Error::from(RecallError::DatabaseRead(format!(
                "cannot read database structure for classify --dry-run: {error}; \
                 run `recall rebuild` to restore the required schema, then retry"
            )))
        } else {
            error.into()
        }
    })?;
    let rows = stmt.query_map([all], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, Option<String>>(1)?.unwrap_or_default(),
            row.get::<_, Option<String>>(2)?.unwrap_or_default(),
            row.get::<_, Option<String>>(3)?,
            row.get::<_, Option<String>>(4)?,
        ))
    })?;

    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

enum Attempt {
    Completed(Vec<ClassifyOutcome>),
    Retry,
}

fn classify_attempt(
    conn: &mut Connection,
    all: bool,
    dry_run: bool,
    read_origin: &mut impl FnMut(File, &str, &str, &str) -> Result<bool, &'static str>,
    observe: &mut impl FnMut(ClassifyPhase),
) -> Result<Attempt> {
    let version: i64 = conn.query_row("PRAGMA main.data_version", [], |r| r.get(0))?;
    let rows = read_classify_rows(conn, all, dry_run)?;
    observe(ClassifyPhase::Snapshot);
    let mut outcomes = Vec::new();
    let mut files = Vec::new();
    let mut unavailable = BTreeMap::<&str, usize>::new();
    for (session_id, source, path, previous, first_turn) in rows {
        let (before, file) = open_classification_file(&path);
        let origin = match file {
            Ok(file) => {
                let origin = read_origin(file, &path, &source, &session_id);
                if before != open_classification_file(&path).0 {
                    return Ok(Attempt::Retry);
                }
                origin
            }
            Err(reason) => Err(reason),
        };
        if !dry_run {
            files.push((path, before));
        }
        let origin = match origin {
            Ok(origin) => origin,
            Err(reason) => {
                *unavailable.entry(reason).or_default() += 1;
                if previous.is_some() {
                    continue;
                }
                false
            }
        };
        let first_turn = first_turn.unwrap_or_default();
        outcomes.push(ClassifyOutcome {
            session_id,
            session_type: classify_session(&first_turn, origin),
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
        });
    }
    observe(ClassifyPhase::Prepared);
    if !dry_run {
        let tx = match conn.transaction_with_behavior(TransactionBehavior::Immediate) {
            Ok(tx) => tx,
            Err(error) if error.sqlite_error_code() == Some(ErrorCode::DatabaseBusy) => {
                return Ok(Attempt::Retry);
            }
            Err(error) => return Err(error.into()),
        };
        let current: i64 = tx.query_row("PRAGMA main.data_version", [], |r| r.get(0))?;
        if current != version
            || files
                .iter()
                .any(|(path, state)| open_classification_file(path).0 != *state)
        {
            tx.rollback()?;
            return Ok(Attempt::Retry);
        }
        {
            let mut update = tx.prepare("UPDATE sessions SET session_type = ?2 WHERE session_id = ?1 AND session_type IS NOT ?2")?;
            for o in &outcomes {
                update.execute(rusqlite::params![o.session_id, o.session_type.as_str()])?;
                observe(ClassifyPhase::Updated);
            }
        }
        tx.commit()?;
    }
    for (reason, count) in unavailable {
        eprintln!(
            "warning: provenance unavailable ({reason}): {count} session(s); existing labels retained, unclassified rows use first-turn fallback"
        );
    }
    Ok(Attempt::Completed(outcomes))
}

fn reclassify_sessions_observed(
    conn: &mut Connection,
    all: bool,
    dry_run: bool,
    mut read_origin: impl FnMut(File, &str, &str, &str) -> Result<bool, &'static str>,
    mut observe: impl FnMut(ClassifyPhase),
) -> Result<Vec<ClassifyOutcome>> {
    for _ in 0..3 {
        match classify_attempt(conn, all, dry_run, &mut read_origin, &mut observe)? {
            Attempt::Completed(outcomes) => return Ok(outcomes),
            Attempt::Retry => observe(ClassifyPhase::Retry),
        }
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
