use std::collections::HashMap;

use anyhow::Result;
use itertools::Itertools as _;
use rusqlite::{Connection, Row, Transaction, TransactionBehavior};
use tracing::{debug, info};

use super::ReuseStats;
use super::chunk_state::{self, chunks_pending};
use super::chunker::{ChunkFormat, visit_chunks};
use crate::batch::split_batch;
use crate::db::{ChunkRemoval, json_ids, read_tuples};
use crate::index_observer::Observer;
use crate::parser::{Message, Role};
use std::time::Instant;

#[derive(Debug, Default)]
pub(crate) struct ChunkStats {
    pub chunks_created: usize,
    pub message_batches: usize,
    pub messages_read: usize,
}

impl ChunkStats {
    pub(super) fn message_scans(&self) -> usize {
        usize::from(self.message_batches > 0)
    }
}

const CHUNK_BATCH_SESSIONS: usize = 64;

pub(super) const CREATE_CHUNK_MESSAGE_ROWS: &str = "CREATE TEMP TABLE chunk_message_rows (
         session_id TEXT NOT NULL,
         message_rowid INTEGER NOT NULL,
         text_bytes INTEGER NOT NULL,
         PRIMARY KEY (session_id, message_rowid)
     ) WITHOUT ROWID;";
pub(super) const STAGE_CHUNK_MESSAGES: &str = concat!(
    "INSERT INTO chunk_message_rows (session_id, message_rowid, text_bytes)
     SELECT m.session_id, m.rowid, length(CAST(m.text AS BLOB))
     FROM messages m CROSS JOIN sessions s ON s.session_id = m.session_id
     WHERE ",
    chunks_pending!()
);
pub(super) const READ_CHUNK_BATCH: &str = "SELECT r.session_id, m.rowid, m.role, m.text
     FROM chunk_message_rows r CROSS JOIN messages m ON m.rowid = r.message_rowid
     WHERE r.session_id >= ?1 AND r.session_id <= ?2
     ORDER BY r.session_id, r.message_rowid";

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
    if !tx
        .prepare(concat!("SELECT 1 FROM sessions WHERE ", chunks_pending!()))?
        .exists([])?
    {
        observer.set_counts([
            ("sessions_chunk_pending", 0),
            ("sessions_chunk_remaining", 0),
            ("sessions_chunked_empty", 0),
        ]);
        stage.finish("no pending sessions");
        return Ok(ChunkStats::default());
    }
    tx.execute_batch(CREATE_CHUNK_MESSAGE_ROWS)?;
    tx.execute(STAGE_CHUNK_MESSAGES, [])?;
    let sessions: Vec<(String, Option<i64>, i64)> = read_tuples(
        &tx,
        concat!(
            "SELECT s.session_id, s.timestamp, COALESCE(SUM(r.text_bytes), 0)
             FROM sessions s LEFT JOIN chunk_message_rows r ON r.session_id = s.session_id
             WHERE ",
            chunks_pending!(),
            " GROUP BY s.session_id ORDER BY s.session_id"
        ),
    )?;
    let total = sessions.len();
    observer.set_counts([
        ("sessions_chunk_pending", total),
        ("sessions_chunk_remaining", total),
    ]);
    let mut empty = 0;
    info!(count = total, "Chunking sessions");

    let mut stats = ChunkStats::default();
    let mut remaining = sessions.as_slice();
    while !remaining.is_empty() {
        let (batch, rest) = split_batch(remaining, CHUNK_BATCH_SESSIONS, |session| session.2);
        let mut stmt = tx.prepare_cached(READ_CHUNK_BATCH)?;
        let rows = stmt.query_map([&batch[0].0, &batch[batch.len() - 1].0], |row| {
            let session: String = row.get(0)?;
            let message = read_chunk_message(row, 1, &session)?;
            stats.messages_read += 1;
            Ok(message.map(|m| (session, m)))
        })?;
        let mut messages = rows.process_results(|rows| rows.flatten().into_group_map())?;
        stats.message_batches += 1;
        let completed_before_batch = total - remaining.len();
        for (offset, (session_id, timestamp, _)) in batch.iter().enumerate() {
            let body = messages.remove(session_id).unwrap_or_default();
            let created = visit_chunks(&body, ChunkFormat::Fragmented, |text, lo, hi| {
                insert_chunk(&tx, session_id, *timestamp, text, lo, hi)
            })?;
            stats.chunks_created += created;
            empty += usize::from(created == 0);
            chunk_state::record_chunked(&tx, session_id)?;
            stage.progress(completed_before_batch + offset + 1, total);
        }
        remaining = rest;
    }
    tx.execute_batch("DROP TABLE chunk_message_rows;")?;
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
        batches = stats.message_batches,
        scans = stats.message_scans(),
        messages = stats.messages_read,
        "Chunking complete"
    );
    Ok(stats)
}

pub(super) fn read_chunk_message(
    row: &Row<'_>,
    start: usize,
    session_id: &str,
) -> rusqlite::Result<Option<(i64, Message)>> {
    let rowid = row.get(start)?;
    let role_str: String = row.get(start + 1)?;
    let text = row.get(start + 2)?;
    let Some(role) = Role::from_db(&role_str) else {
        debug!(role = %role_str, session_id, "unknown role");
        return Ok(None);
    };
    Ok(Some((rowid, Message { role, text })))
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
    known_unembedded: bool,
    stats: &mut ReuseStats,
) -> Result<()> {
    let start = Instant::now();
    let mut copies = HashMap::<String, [Vec<i64>; 2]>::new();
    {
        let mut stmt = tx.prepare_cached(
            "SELECT content, id, NOT ?2 AND vec_rowid_lo IS NOT NULL
             FROM qa_chunks WHERE session_id = ?1 ORDER BY id DESC",
        )?;
        let params = rusqlite::params![session_id, known_unembedded];
        for row in stmt.query_map(params, |r| r.try_into())? {
            let (text, id, has_vector): (_, _, bool) = row?;
            copies.entry(text).or_default()[usize::from(has_vector)].push(id);
        }
    }
    visit_chunks(messages, ChunkFormat::Fragmented, |text, lo, hi| {
        let reused = copies.get_mut(text).and_then(|[plain, embedded]| {
            embedded
                .pop()
                .map(|id| (id, true))
                .or_else(|| plain.pop().map(|id| (id, false)))
        });
        if let Some((id, has_vector)) = reused {
            tx.prepare_cached("UPDATE qa_chunks SET timestamp = ?1, src_rowid_lo = ?2, src_rowid_hi = ?3 WHERE id = ?4")?.execute(
                rusqlite::params![timestamp, lo, hi, id])?;
            stats.matched += 1;
            stats.embedded += usize::from(has_vector);
        } else {
            insert_chunk(tx, session_id, timestamp, text, lo, hi)?;
            stats.created += 1;
        }
        Ok(())
    })?;
    let has_vectors = copies.values().any(|[_, embedded]| !embedded.is_empty());
    let ids = json_ids(copies.into_values().flatten().flatten());
    if ids != "[]" {
        stats.removed += ChunkRemoval::Unmatched {
            ids: &ids,
            has_vectors,
        }
        .execute(tx)?;
    }

    chunk_state::record_chunked(tx, session_id)?;
    stats.seconds += start.elapsed().as_secs_f64();
    Ok(())
}
