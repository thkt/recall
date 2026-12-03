use std::collections::HashSet;
use std::path::Path;
use std::result::Result as StdResult;

use anyhow::Result;
use rusqlite::Connection;
use tracing::debug;

use super::chunker;
use super::chunks::read_chunk_message;
use super::diagnostics::{LogRead, read_log};
use super::insert_session_files;
use crate::parser::{Source, parse_session_including_empty};

pub(super) fn backfill_rowid_ranges(conn: &mut Connection) -> Result<usize> {
    let sessions: Vec<String> = conn
        .prepare(
            "SELECT DISTINCT s.session_id, s.timestamp FROM sessions s \
             JOIN qa_chunks c ON c.session_id = s.session_id \
             WHERE c.src_rowid_lo IS NULL",
        )?
        .query_map([], |row| {
            row.get::<_, Option<i64>>(1)?;
            row.get(0)
        })?
        .collect::<StdResult<_, _>>()?;

    if sessions.is_empty() {
        return Ok(0);
    }

    let tx = conn.transaction()?;
    let mut backfilled = 0;
    for session_id in &sessions {
        let messages = tx
            .prepare_cached(
                "SELECT rowid, role, text FROM messages WHERE session_id = ? ORDER BY rowid",
            )?
            .query_map([session_id], |row| {
                read_chunk_message(row, 0, |role| debug!(%role, session_id, "unknown role"))
            })?
            .filter_map(StdResult::transpose)
            .collect::<StdResult<Vec<_>, _>>()?;
        // Rows predating source ranges were stored at the original Q&A boundaries.
        let mut chunks = Vec::new();
        chunker::visit_qa_chunks(&messages, |chunk| chunks.push(chunk));
        let mut chunks = chunks.into_iter();
        drop(messages);
        let rederived = chunks.len();
        let updates = tx
            .prepare_cached("SELECT id, content FROM qa_chunks WHERE session_id = ? ORDER BY id")?
            .query_map([session_id], |row| {
                let (id, content): (i64, String) = row.try_into()?;
                Ok(chunks
                    .next()
                    .filter(|chunk| chunk.content == content)
                    .map(|chunk| (chunk.src_rowid_lo, chunk.src_rowid_hi, id)))
            })?
            .collect::<StdResult<Vec<_>, _>>()?;
        if updates.len() != rederived {
            debug!(%session_id, stored = updates.len(), rederived, "rowid backfill skipped: count mismatch");
            continue;
        }
        if updates.contains(&None) {
            debug!(%session_id, "rowid backfill skipped: content mismatch");
            continue;
        }
        for bounds in updates.into_iter().flatten() {
            tx.execute(
                "UPDATE qa_chunks SET src_rowid_lo = ?1, src_rowid_hi = ?2 WHERE id = ?3",
                bounds,
            )?;
        }
        backfilled += 1;
    }

    tx.commit()?;

    Ok(backfilled)
}

pub(super) fn backfill_session_files<'a>(
    conn: &mut Connection,
    inputs: impl Iterator<Item = &'a Path>,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<usize> {
    let sessions: Vec<(String, String, String)> = conn
        .prepare("SELECT session_id, file_path, source FROM sessions WHERE files_scanned IS NULL")?
        .query_map([], |row| row.try_into())?
        .collect::<StdResult<_, _>>()?;
    if sessions.is_empty() {
        return Ok(0);
    }

    let inputs: HashSet<_> = inputs.collect();
    let total = sessions.len();
    let mut marked = 0;
    let tx = conn.transaction()?;
    for (done, (session_id, file_path, source)) in sessions.iter().enumerate() {
        on_progress(done, total);
        let path = Path::new(file_path);
        let scanned = match Source::from_db(source) {
            None => Vec::new(),
            Some(_) if !inputs.contains(path) => continue,
            Some(source) => match read_log(&tx, path, source, parse_session_including_empty)? {
                LogRead::Parsed(parsed) => parsed.scanned_files,
                LogRead::Empty => Vec::new(),
                LogRead::Unreadable => continue,
            },
        };
        insert_session_files(&tx, session_id, &scanned)?;
        tx.prepare_cached("UPDATE sessions SET files_scanned = 1 WHERE session_id = ?")?
            .execute([session_id])?;
        marked += 1;
    }
    tx.commit()?;

    Ok(marked)
}
