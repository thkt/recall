use std::collections::HashMap;
use std::result::Result as StdResult;

use anyhow::Result;
use rusqlite::{Connection, Transaction, TransactionBehavior};
use tracing::{debug, info};

use super::ReuseStats;
use super::chunk_state::{self, chunks_pending};
use crate::chunker;
use crate::db::ChunkRemoval;
use crate::index_observer::Observer;
use crate::parser::{Message, Role};
use std::time::Instant;

#[derive(Default)]
pub(crate) struct ChunkStats {
    pub chunks_created: usize,
    pub sessions_chunked: usize,
    pub message_batches: usize,
    pub message_scans: usize,
    pub messages_read: usize,
}

const CHUNK_BATCH_SESSIONS: usize = 64;
const CHUNK_BATCH_BYTES: i64 = 8 * 1024 * 1024;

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

type PendingChunkSession = (String, Option<i64>, i64);

pub(super) fn chunk_batch_len(sessions: &[PendingChunkSession]) -> usize {
    let mut bytes = 0_i64;
    let mut count = 0;
    for (_, _, size) in sessions.iter().take(CHUNK_BATCH_SESSIONS) {
        if count > 0 && size.saturating_add(bytes) > CHUNK_BATCH_BYTES {
            break;
        }
        bytes = bytes.saturating_add(*size);
        count += 1;
    }
    count
}

#[cfg(test)]
pub(crate) fn index_chunks(conn: &mut Connection) -> Result<ChunkStats> {
    index_chunks_observed(conn, &Observer::default())
}

pub(super) fn index_chunks_observed(
    conn: &mut Connection,
    observer: &Observer,
) -> Result<ChunkStats> {
    let stage = observer.stage("chunking");
    observer.count("sessions_chunked_committed", 0);
    observer.count("chunks_created_committed", 0);
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let pending: bool = tx.query_row(
        concat!(
            "SELECT EXISTS(SELECT 1 FROM sessions WHERE ",
            chunks_pending!(),
            ")"
        ),
        [],
        |row| row.get(0),
    )?;
    if !pending {
        observer.count("sessions_chunk_pending", 0);
        observer.count("sessions_chunk_remaining", 0);
        observer.count("sessions_chunked_empty", 0);
        stage.finish("no pending sessions");
        return Ok(ChunkStats::default());
    }

    let sessions = stage_pending_sessions(&tx)?;
    let total = sessions.len();
    observer.count("sessions_chunk_pending", total);
    observer.count("sessions_chunk_remaining", total);
    let mut empty = 0;
    info!(count = total, "Chunking sessions");

    let mut stats = ChunkStats {
        message_scans: 1,
        ..ChunkStats::default()
    };
    let mut remaining = sessions.as_slice();
    while !remaining.is_empty() {
        let (batch, rest) = remaining.split_at(chunk_batch_len(remaining));
        let mut messages = read_chunk_batch(&tx, batch, &mut stats)?;
        stats.message_batches += 1;
        for (session_id, timestamp, _) in batch {
            let body = messages.remove(session_id).unwrap_or_default();
            let chunks = chunker::chunk_messages(&body);
            if chunks.is_empty() {
                empty += 1;
            }
            for chunk in &chunks {
                insert_chunk(&tx, session_id, *timestamp, chunk)?;
            }
            stats.chunks_created += chunks.len();
            chunk_state::record_chunked(&tx, session_id)?;
            stats.sessions_chunked += 1;
            stage.progress(stats.sessions_chunked, total);
        }
        remaining = rest;
    }
    tx.execute_batch("DROP TABLE chunk_message_rows;")?;
    tx.commit()?;
    observer.count("sessions_chunk_remaining", 0);
    observer.count("sessions_chunked_committed", stats.sessions_chunked);
    observer.count("sessions_chunked_empty", empty);
    observer.count("chunks_created_committed", stats.chunks_created);
    stage.finish("committed");
    debug!(
        sessions = stats.sessions_chunked,
        batches = stats.message_batches,
        scans = stats.message_scans,
        messages = stats.messages_read,
        "Chunking complete"
    );
    Ok(stats)
}

fn stage_pending_sessions(tx: &Transaction) -> Result<Vec<PendingChunkSession>> {
    tx.execute_batch(CREATE_CHUNK_MESSAGE_ROWS)?;
    tx.execute(STAGE_CHUNK_MESSAGES, [])?;
    let sessions: Vec<PendingChunkSession> = {
        let mut stmt = tx.prepare(concat!(
            "SELECT s.session_id, s.timestamp, COALESCE(SUM(r.text_bytes), 0)
             FROM sessions s LEFT JOIN chunk_message_rows r ON r.session_id = s.session_id
             WHERE ",
            chunks_pending!(),
            " GROUP BY s.session_id ORDER BY s.session_id"
        ))?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
        rows.collect::<StdResult<_, _>>()?
    };
    Ok(sessions)
}

fn read_chunk_batch(
    tx: &Transaction,
    batch: &[PendingChunkSession],
    stats: &mut ChunkStats,
) -> Result<HashMap<String, Vec<(i64, Message)>>> {
    let mut messages: HashMap<String, Vec<(i64, Message)>> = HashMap::new();
    {
        let mut stmt = tx.prepare_cached(READ_CHUNK_BATCH)?;
        let mut rows = stmt.query(rusqlite::params![batch[0].0, batch[batch.len() - 1].0])?;
        while let Some(row) = rows.next()? {
            let session_id: String = row.get(0)?;
            let rowid = row.get(1)?;
            let role_str: String = row.get(2)?;
            let text = row.get(3)?;
            stats.messages_read += 1;
            let Some(role) = Role::from_db(&role_str) else {
                debug!(role = %role_str, session_id, "unknown role");
                continue;
            };
            messages
                .entry(session_id)
                .or_default()
                .push((rowid, Message { role, text }));
        }
    }
    Ok(messages)
}

fn insert_chunk(
    tx: &Transaction,
    session_id: &str,
    timestamp: Option<i64>,
    chunk: &chunker::QAChunk,
) -> Result<()> {
    tx.prepare_cached(
        "INSERT INTO qa_chunks (session_id, content, timestamp, src_rowid_lo, src_rowid_hi)
         VALUES (?1, ?2, ?3, ?4, ?5)",
    )?
    .execute(rusqlite::params![
        session_id,
        chunk.content,
        timestamp,
        chunk.src_rowid_lo,
        chunk.src_rowid_hi
    ])?;
    Ok(())
}

pub(super) fn reconcile_chunks(
    tx: &Transaction,
    session_id: &str,
    messages: &[(i64, Message)],
    timestamp: Option<i64>,
    known_unembedded: bool,
) -> Result<ReuseStats> {
    let start = Instant::now();
    // pop() takes an embedded duplicate first, then the lowest id in the same group.
    let mut stored = HashMap::<String, Vec<(i64, bool)>>::new();
    {
        let mut stmt = tx.prepare_cached(
            "SELECT content, id, vec_rowid_lo IS NOT NULL FROM qa_chunks WHERE session_id = ? ORDER BY id DESC",
        )?;
        let mut rows = stmt.query([session_id])?;
        while let Some(row) = rows.next()? {
            let embedded = !known_unembedded && row.get(2)?;
            stored
                .entry(row.get(0)?)
                .or_default()
                .push((row.get(1)?, embedded));
        }
    }
    for copies in stored.values_mut() {
        copies.sort_by_key(|&(_, embedded)| embedded);
    }
    let mut stats = ReuseStats::default();
    for chunk in chunker::chunk_messages(messages) {
        if let Some((id, embedded)) = stored.get_mut(&chunk.content).and_then(Vec::pop) {
            tx.prepare_cached("UPDATE qa_chunks SET timestamp = ?1, src_rowid_lo = ?2, src_rowid_hi = ?3 WHERE id = ?4")?.execute(
                rusqlite::params![timestamp, chunk.src_rowid_lo, chunk.src_rowid_hi, id])?;
            stats.matched += 1;
            stats.embedded += usize::from(embedded);
        } else {
            insert_chunk(tx, session_id, timestamp, &chunk)?;
            stats.created += 1;
        }
    }
    stats.removed =
        ChunkRemoval::Unmatched(stored.into_values().flatten().collect()).execute(tx)?;

    chunk_state::record_chunked(tx, session_id)?;
    stats.seconds = start.elapsed().as_secs_f64();
    Ok(stats)
}
