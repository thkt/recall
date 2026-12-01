use std::collections::HashMap;

use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, Params, Row, Statement};
use tracing::warn;

use super::{SearchResult, SessionData, TextHits};

fn lookup<T>(
    stmt: &mut Statement<'_>,
    params: impl Params,
    session_id: &str,
    read: impl FnOnce(&Row<'_>) -> rusqlite::Result<T>,
) -> Option<T> {
    stmt.query_row(params, read)
        .optional()
        .unwrap_or_else(|error| {
            warn!(target: "recall::search", %error, session_id, "snippet extraction failed");
            None
        })
}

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
            let sid = &session.session_id;
            let text = hits.sessions.get(sid).and_then(|hit| {
                let best = rusqlite::params![sid, hit.best_row];
                lookup(&mut ranged, best, sid, |r| {
                    let id = r.get(0)?;
                    Ok((r.get(1)?, Some(id)))
                })
                .or_else(|| lookup(&mut legacy, best, sid, |r| Ok((r.get(0)?, None))))
                .or_else(|| {
                    lookup(
                        &mut snippet,
                        rusqlite::params![fts_query?, hit.first_row],
                        sid,
                        |r| Ok((r.get(0)?, None)),
                    )
                })
            });
            let (excerpt, chunk_id) = text
                .or_else(|| {
                    let id = *vec_chunks.get(sid)?;
                    lookup(&mut vector, [id], sid, |r| Ok((r.get(0)?, Some(id))))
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
