use std::ffi::OsString;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::result::Result as StdResult;

use anyhow::Result;
use rusqlite::types::ToSqlOutput;
use rusqlite::{Connection, Transaction};

use super::scan::{LogPresence, ScanCoverage};
use crate::parser::LineDiagnostics;
use crate::parser::{ParseResult, Source};

#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq))]
pub struct FileParseDiagnostics {
    pub file_path: PathBuf,
    pub source: Source,
    pub lines: LineDiagnostics,
    pub read_error: bool,
}

fn path_key(path: &Path) -> ToSqlOutput<'_> {
    match path.to_str() {
        Some(path) => path.into(),
        None => path.as_os_str().as_bytes().into(),
    }
}

pub(super) fn save_read_error(tx: &Transaction, path: &Path, source: Source) -> Result<()> {
    tx.execute(
        "INSERT INTO parse_diagnostics (file_path, source, read_error) VALUES (?1, ?2, 1)
         ON CONFLICT(file_path) DO UPDATE SET read_error = 1",
        rusqlite::params![path_key(path), source.as_str()],
    )?;
    Ok(())
}

pub(super) enum LogRead {
    Parsed(ParseResult),
    Empty,
    Unreadable,
}

pub(super) fn read_log(
    tx: &Transaction,
    path: &Path,
    source: Source,
    parse: impl FnOnce(&Path, Source) -> Result<Option<ParseResult>>,
) -> Result<LogRead> {
    let parsed = match parse(path, source) {
        Ok(Some(parsed)) => parsed,
        Ok(None) => return Ok(LogRead::Empty),
        Err(_) => {
            save_read_error(tx, path, source)?;
            return Ok(LogRead::Unreadable);
        }
    };
    let lines = parsed.diagnostics;
    let path = path_key(path);
    if lines.is_empty() {
        tx.execute("DELETE FROM parse_diagnostics WHERE file_path = ?", [path])?;
    } else {
        tx.execute(
            "INSERT OR REPLACE INTO parse_diagnostics
             (file_path, source, invalid_json_lines, invalid_utf8_lines, incomplete_tail_lines)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![
                path,
                source.as_str(),
                lines.invalid_json_lines,
                lines.invalid_utf8_lines,
                lines.incomplete_tail_lines
            ],
        )?;
    }
    Ok(LogRead::Parsed(parsed))
}

pub(super) fn load_parse_diagnostics(conn: &Connection) -> Result<Vec<FileParseDiagnostics>> {
    let mut stmt = conn.prepare(
        "SELECT CAST(file_path AS BLOB), source, invalid_json_lines, invalid_utf8_lines,
                incomplete_tail_lines, read_error FROM parse_diagnostics ORDER BY file_path",
    )?;
    let rows = stmt.query_map([], |row| {
        let source: String = row.get(1)?;
        let file_path = PathBuf::from(OsString::from_vec(row.get(0)?));
        let lines = LineDiagnostics {
            invalid_json_lines: row.get(2)?,
            invalid_utf8_lines: row.get(3)?,
            incomplete_tail_lines: row.get(4)?,
        };
        let read_error = row.get(5)?;
        Ok(Source::from_db(&source).map(|source| FileParseDiagnostics {
            file_path,
            source,
            lines,
            read_error,
        }))
    })?;
    rows.filter_map(StdResult::transpose)
        .collect::<StdResult<_, _>>()
        .map_err(Into::into)
}

pub(super) fn cleanup_parse_diagnostics(tx: &Transaction, scan: &ScanCoverage) -> Result<usize> {
    let diagnostics = load_parse_diagnostics(tx)?;
    let mut remaining = diagnostics.len();
    for diagnostic in diagnostics {
        if scan.presence(Some(diagnostic.source), &diagnostic.file_path)
            == LogPresence::ConfirmedMissing
        {
            let removed = tx.execute(
                "DELETE FROM parse_diagnostics WHERE file_path = ?1
                 AND NOT EXISTS (SELECT 1 FROM sessions WHERE file_path = ?1)",
                [path_key(&diagnostic.file_path)],
            )?;
            remaining -= usize::from(removed > 0);
        }
    }
    Ok(remaining)
}
