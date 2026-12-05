use std::path::Path;

use anyhow::Result;
use rusqlite::{Connection, Transaction};
use tracing::debug;

use super::chunker::{ChunkFormat, visit_chunks};
use super::chunks::read_chunk_message;
use super::diagnostics::{LogRead, record_log_read};
use super::insert_session_files;
use crate::db::{collect_present, execute_rows, read_rows, read_tuples};
use crate::parser::{Source, parse_log};

fn backfill<T>(
    conn: &mut Connection,
    sessions: &[T],
    mut update: impl FnMut(&Transaction, usize, &T) -> Result<bool>,
) -> Result<usize> {
    if sessions.is_empty() {
        return Ok(0);
    }
    let tx = conn.transaction()?;
    let mut marked = 0;
    for (position, session) in sessions.iter().enumerate() {
        marked += usize::from(update(&tx, position, session)?);
    }
    tx.commit()?;
    Ok(marked)
}

pub(super) fn backfill_rowid_ranges(conn: &mut Connection) -> Result<usize> {
    let sessions: Vec<String> = read_rows(
        conn,
        "SELECT DISTINCT s.session_id, s.timestamp FROM sessions s \
             JOIN qa_chunks c ON c.session_id = s.session_id \
             WHERE c.src_rowid_lo IS NULL",
        [],
        |row| {
            row.get::<_, Option<i64>>(1)?;
            row.get(0)
        },
    )?;
    backfill(conn, &sessions, |tx, _, session_id| {
        let mut messages = tx.prepare_cached(
            "SELECT rowid, role, text FROM messages WHERE session_id = ? ORDER BY rowid",
        )?;
        let messages: Vec<_> = collect_present(
            messages.query_map([session_id], |row| read_chunk_message(row, 0, session_id))?,
        )?;
        let mut query = tx
            .prepare_cached("SELECT id, content FROM qa_chunks WHERE session_id = ? ORDER BY id")?;
        let mut stored = 0;
        let mut rows = query
            .query_map([session_id], |row| <(i64, String)>::try_from(row))?
            .inspect(|_| stored += 1);
        let mut updates = Vec::new();
        let rederived = visit_chunks(&messages, ChunkFormat::Original, |text, lo, hi| {
            if let Some((id, content)) = rows.next().transpose()?
                && text == content
            {
                updates.push((lo, hi, id));
            }
            Ok(())
        })?;
        rows.try_for_each(|row| row.map(drop))?;
        drop(messages);
        if stored != rederived {
            debug!(%session_id, stored, rederived, "rowid backfill skipped: count mismatch");
            return Ok(false);
        }
        if updates.len() != stored {
            debug!(%session_id, "rowid backfill skipped: content mismatch");
            return Ok(false);
        }
        let mut update = tx.prepare_cached(
            "UPDATE qa_chunks SET src_rowid_lo = ?1, src_rowid_hi = ?2 WHERE id = ?3",
        )?;
        execute_rows(&mut update, updates)?;
        Ok(true)
    })
}

pub(super) fn backfill_session_files(
    conn: &mut Connection,
    is_input: impl Fn(&Path) -> bool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<usize> {
    let sessions: Vec<(String, String, String)> = read_tuples(
        conn,
        "SELECT session_id, file_path, source FROM sessions WHERE files_scanned IS NULL",
    )?;
    backfill(
        conn,
        &sessions,
        |tx, done, (session_id, file_path, source)| {
            on_progress(done, sessions.len());
            let path = Path::new(file_path);
            let scanned = match Source::from_db(source) {
                None => Vec::new(),
                Some(_) if !is_input(path) => return Ok(false),
                Some(source) => {
                    match record_log_read(tx, path, source, parse_log(path, source, None))? {
                        LogRead::Parsed(parsed) => parsed.scanned_files,
                        LogRead::Empty => Vec::new(),
                        LogRead::Unreadable => return Ok(false),
                    }
                }
            };
            insert_session_files(tx, session_id, &scanned)?;
            tx.prepare_cached("UPDATE sessions SET files_scanned = 1 WHERE session_id = ?")?
                .execute([session_id])?;
            Ok(true)
        },
    )
}
