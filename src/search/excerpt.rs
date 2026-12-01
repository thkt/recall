use std::collections::HashMap;

use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, Row};
use tracing::warn;

use super::{SearchResult, SessionData, TextHits};

pub(super) fn fetch_chunks(
    conn: &Connection,
    fts_query: Option<&str>,
    hits: &TextHits,
    sessions: Vec<SessionData>,
    vec_chunks: &HashMap<String, i64>,
) -> Result<Vec<SearchResult>> {
    if sessions.is_empty() {
        return Ok(Vec::new());
    }
    let mut ranged = conn.prepare(
        "SELECT c.id, MAX(c.content) FROM qa_chunks c \
        WHERE c.session_id = ?1 AND c.src_rowid_lo IS NOT NULL \
          AND ?2 BETWEEN c.src_rowid_lo AND c.src_rowid_hi HAVING COUNT(*) = 1",
    )?;
    let mut legacy = conn.prepare(
        "SELECT MAX(c.content) FROM qa_chunks c \
        WHERE c.session_id = ?1 AND c.src_rowid_lo IS NULL \
          AND instr(c.content, (SELECT text FROM messages WHERE rowid = ?2)) > 0 \
        HAVING COUNT(*) = 1",
    )?;
    let mut snippet = conn.prepare(
        "SELECT snippet(messages, 2, '**', '**', '...', 20) \
               FROM messages WHERE messages MATCH ?1 AND rowid = ?2",
    )?;
    let mut vector = conn.prepare("SELECT content FROM qa_chunks WHERE id = ?1")?;
    Ok(sessions
        .into_iter()
        .map(|session| {
            let session_id = &session.session_id;
            let optional = |result: rusqlite::Result<_>| {
                result.optional().unwrap_or_else(|error| {
                    warn!(target: "recall::search", %error, session_id, "snippet extraction failed");
                    None
                })
            };
            let without_chunk_id = |r: &Row<'_>| Ok((r.get(0)?, None));
            let text = hits.sessions.get(session_id).and_then(|hit| {
                let best = rusqlite::params![session_id, hit.best_row];
                optional(ranged.query_row(best, |r| {
                    let id = r.get(0)?;
                    Ok((r.get(1)?, Some(id)))
                }))
                .or_else(|| optional(legacy.query_row(best, without_chunk_id)))
                .or_else(|| {
                    let first = rusqlite::params![fts_query?, hit.first_row];
                    optional(snippet.query_row(first, without_chunk_id))
                })
            });
            let (excerpt, chunk_id) = text
                .or_else(|| {
                    let id = *vec_chunks.get(session_id)?;
                    optional(vector.query_row([id], |r| Ok((r.get(0)?, Some(id)))))
                })
                .unwrap_or_default();
            SearchResult {
                session,
                excerpt,
                chunk_id,
            }
        })
        .collect())
}
