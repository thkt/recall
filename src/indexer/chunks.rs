use std::cmp::Reverse;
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

pub(super) const SESSION_MESSAGES: &str = "SELECT c1 AS role, c2 AS text, id FROM messages_content
     WHERE c0 = ?1 AND id BETWEEN ?2 AND ?3 ORDER BY id";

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
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<i64>>(1)?,
                lo,
                hi,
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
        let mut read = tx.prepare(SESSION_MESSAGES)?;
        for (i, (session_id, timestamp, lo, hi)) in sessions.iter().enumerate() {
            let mut body = Vec::new();
            let mut bytes = 0;
            let mut rows = read.query((session_id, lo, hi))?;
            while let Some(row) = rows.next()? {
                let (role, text, rowid): (String, String, i64) = row.try_into()?;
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
    struct SavedChunk {
        id: i64,
        has_vector: bool,
        same_timestamp: bool,
        lo: Option<i64>,
        hi: Option<i64>,
    }
    let mut copies = HashMap::<String, Vec<SavedChunk>>::new();
    {
        let mut stmt = tx.prepare_cached(concat!(
            "SELECT content, id, NOT ",
            chunk_pending!(),
            ", timestamp IS ?2, src_rowid_lo, src_rowid_hi
             FROM qa_chunks WHERE session_id = ?1"
        ))?;
        let mut rows = stmt.query((session_id, timestamp))?;
        while let Some(row) = rows.next()? {
            copies
                .entry(row.get(0)?)
                .or_insert_with(|| Vec::with_capacity(1))
                .push(SavedChunk {
                    id: row.get(1)?,
                    has_vector: row.get(2)?,
                    same_timestamp: row.get(3)?,
                    lo: row.get_ref(4)?.as_i64().ok(),
                    hi: row.get_ref(5)?.as_i64().ok(),
                });
        }
    }
    for group in copies.values_mut().filter(|group| group.len() > 1) {
        group.sort_unstable_by_key(|chunk| (chunk.has_vector, Reverse(chunk.id)));
    }
    visit_chunks(messages, |text, lo, hi| {
        if let Some(saved) = copies.get_mut(text).and_then(Vec::pop) {
            if !saved.same_timestamp || saved.lo != Some(lo) || saved.hi != Some(hi) {
                tx.prepare_cached("UPDATE qa_chunks SET timestamp = ?1, src_rowid_lo = ?2, src_rowid_hi = ?3 WHERE id = ?4")?
                    .execute((timestamp, lo, hi, saved.id))?;
            }
            stats.matched += 1;
            stats.embedded += usize::from(saved.has_vector);
        } else {
            insert_chunk(tx, session_id, timestamp, text, lo, hi)?;
            stats.created += 1;
        }
        Ok(())
    })?;
    let mut unused = copies
        .into_values()
        .flatten()
        .map(|saved| saved.id)
        .peekable();
    if unused.peek().is_some() {
        stats.removed += ChunkRemoval::Unmatched(&json_ids(unused)).execute(tx)?;
    }
    chunk_state::record_chunked(tx, session_id)?;
    stats.seconds += start.elapsed().as_secs_f64();
    Ok(())
}
