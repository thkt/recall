use std::collections::HashMap;

use anyhow::Result;
use rusqlite::{Connection, Transaction, TransactionBehavior};
use tracing::{debug, info};

use super::ReuseStats;
use super::chunk_state::{self, chunks_pending};
use super::chunker::visit_chunks;
use crate::db::{ChunkRemoval, chunk_pending, json_ids, read_rows};
use crate::index_observer::Observer;
use crate::parser::{Message, Role};
use std::time::Instant;

#[derive(Debug, Default)]
pub(crate) struct ChunkStats {
    pub chunks_created: usize,
    pub messages_read: usize,
    pub peak_session_bytes: usize,
}

pub(super) const PENDING_ROWS: &str = concat!(
    "SELECT s.session_id, m.rowid FROM messages m
     CROSS JOIN sessions s ON s.session_id = m.session_id
     WHERE m.rowid BETWEEN ?1 AND ?2 AND ",
    chunks_pending!(),
    " ORDER BY s.session_id, m.rowid"
);
pub(super) const READ_MESSAGE: &str = "SELECT role, text FROM messages WHERE rowid = ?1";

#[cfg(test)]
pub(crate) fn index_chunks(conn: &mut Connection) -> Result<ChunkStats> {
    index_chunks_observed(conn, &Observer::default())
}

pub(super) fn index_chunks_observed(
    conn: &mut Connection,
    observer: &Observer,
) -> Result<ChunkStats> {
    let mut stage = observer.stage("chunking");
    observer.set_counts([
        ("sessions_chunked_committed", 0),
        ("chunks_created_committed", 0),
    ]);
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let (mut start, mut end) = (i64::MAX, i64::MIN);
    let sessions: Vec<_> = read_rows(
        &tx,
        concat!(
            "SELECT session_id, timestamp, message_rowid_lo, message_rowid_hi FROM sessions WHERE ",
            chunks_pending!(),
            " ORDER BY session_id"
        ),
        [],
        |row| {
            let bounds = (row.get_ref(2)?.as_i64(), row.get_ref(3)?.as_i64());
            let (lo, hi) = match bounds {
                (Ok(lo), Ok(hi)) => (lo, hi),
                _ => (i64::MIN, i64::MAX),
            };
            if lo <= hi {
                start = start.min(lo);
                end = end.max(hi);
            }
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<i64>>(1)?,
                lo..=hi,
            ))
        },
    )?;
    let total = sessions.len();
    observer.set_counts([
        ("sessions_chunk_pending", total),
        ("sessions_chunk_remaining", total),
    ]);
    if total == 0 {
        observer.set_counts([("sessions_chunked_empty", 0)]);
        stage.finish("no pending sessions");
        return Ok(ChunkStats::default());
    }
    stage.progress(0, total);
    info!(count = total, "Chunking sessions");
    let mut stats = ChunkStats::default();
    let mut empty = 0;
    {
        let mut keys = tx.prepare(PENDING_ROWS)?;
        let mut read = tx.prepare(READ_MESSAGE)?;
        let mut rows = keys.query([start, end])?;
        let mut next = rows.next()?;
        for (i, (session_id, timestamp, bounds)) in sessions.iter().enumerate() {
            let mut body = Vec::new();
            let mut bytes = 0;
            while let Some(row) = next
                && row.get_ref(0)?.as_str()? == session_id.as_str()
            {
                let rowid = row.get::<_, i64>(1)?;
                next = rows.next()?;
                if !bounds.contains(&rowid) {
                    continue;
                }
                let (role, text): (String, String) = read.query_row([rowid], |r| r.try_into())?;
                stats.messages_read += 1;
                bytes += text.len();
                if let Some(role) = Role::from_db(&role) {
                    body.push((rowid, Message { role, text }));
                } else {
                    debug!(%role, %session_id, "unknown role");
                }
            }
            stats.peak_session_bytes = stats.peak_session_bytes.max(bytes);
            let created = visit_chunks(&body, |text, lo, hi| {
                insert_chunk(&tx, session_id, *timestamp, text, lo, hi)
            })?;
            stats.chunks_created += created;
            empty += usize::from(created == 0);
            if i + 1 < total {
                stage.progress(i + 1, total);
            }
        }
        anyhow::ensure!(next.is_none(), "unmatched message owner during chunking");
    }
    for (session_id, ..) in sessions {
        chunk_state::record_chunked(&tx, &session_id)?;
    }
    stage.progress(total, total);
    tx.commit()?;
    observer.set_counts([
        ("sessions_chunk_remaining", 0),
        ("sessions_chunked_committed", total),
        ("sessions_chunked_empty", empty),
        ("chunks_created_committed", stats.chunks_created),
    ]);
    stage.finish("committed");
    debug!(
        sessions = total,
        peak_session_bytes = stats.peak_session_bytes,
        messages = stats.messages_read,
        "Chunking complete"
    );
    Ok(stats)
}

fn insert_chunk(
    tx: &Transaction,
    session_id: &str,
    timestamp: Option<i64>,
    text: &str,
    lo: i64,
    hi: i64,
) -> Result<()> {
    tx.prepare_cached(
        "INSERT INTO qa_chunks (session_id, content, timestamp, src_rowid_lo, src_rowid_hi)
         VALUES (?1, ?2, ?3, ?4, ?5)",
    )?
    .execute(rusqlite::params![session_id, text, timestamp, lo, hi])?;
    Ok(())
}

pub(super) fn reconcile_chunks(
    tx: &Transaction,
    session_id: &str,
    messages: &[(i64, Message)],
    timestamp: Option<i64>,
    stats: &mut ReuseStats,
) -> Result<()> {
    let start = Instant::now();
    let mut copies = HashMap::<String, Vec<(i64, bool)>>::new();
    {
        let mut stmt = tx.prepare_cached(concat!(
            "SELECT content, id, NOT ",
            chunk_pending!(),
            " AS has_vector FROM qa_chunks WHERE session_id = ?1 ORDER BY has_vector, id DESC"
        ))?;
        for row in stmt.query_map([session_id], |r| r.try_into())? {
            let (text, id, has_vector): (_, _, bool) = row?;
            copies.entry(text).or_default().push((id, has_vector));
        }
    }
    visit_chunks(messages, |text, lo, hi| {
        if let Some((id, has_vector)) = copies.get_mut(text).and_then(Vec::pop) {
            tx.prepare_cached("UPDATE qa_chunks SET timestamp = ?1, src_rowid_lo = ?2, src_rowid_hi = ?3
                WHERE id = ?4 AND (timestamp IS NOT ?1 OR src_rowid_lo IS NOT ?2 OR src_rowid_hi IS NOT ?3)")?.execute(
                rusqlite::params![timestamp, lo, hi, id])?;
            stats.matched += 1;
            stats.embedded += usize::from(has_vector);
        } else {
            insert_chunk(tx, session_id, timestamp, text, lo, hi)?;
            stats.created += 1;
        }
        Ok(())
    })?;
    let mut unused = copies.into_values().flatten().map(|(id, _)| id).peekable();
    if unused.peek().is_some() {
        stats.removed += ChunkRemoval::Unmatched(&json_ids(unused)).execute(tx)?;
    }
    chunk_state::record_chunked(tx, session_id)?;
    stats.seconds += start.elapsed().as_secs_f64();
    Ok(())
}
