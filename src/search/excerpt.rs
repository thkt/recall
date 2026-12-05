use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, Params, Statement, params};
use tracing::warn;

use super::{SearchResult, SessionData, TextHits};

fn lookup(
    stmt: &mut Statement<'_>,
    args: impl Params,
    session_id: &str,
) -> Option<(String, Option<i64>)> {
    stmt.query_row(args, |row| row.try_into())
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
    sessions: impl ExactSizeIterator<Item = (SessionData, Option<i64>)>,
) -> Result<Vec<SearchResult>> {
    if sessions.len() == 0 {
        return Ok(Vec::new());
    }
    let mut ranged = conn.prepare(
        "SELECT MAX(c.content), c.id FROM qa_chunks c \
        WHERE c.session_id = ?1 AND c.src_rowid_lo IS NOT NULL \
          AND ?2 BETWEEN c.src_rowid_lo AND c.src_rowid_hi HAVING COUNT(*) = 1",
    )?;
    let mut legacy = conn.prepare(
        "SELECT MAX(c.content), NULL FROM qa_chunks c \
        WHERE c.session_id = ?1 AND c.src_rowid_lo IS NULL \
          AND instr(c.content, (SELECT text FROM messages WHERE rowid = ?2)) > 0 \
        HAVING COUNT(*) = 1",
    )?;
    let mut snippet = conn.prepare(
        "SELECT snippet(messages, 2, '**', '**', '...', 20), NULL \
               FROM messages WHERE messages MATCH ?1 AND rowid = ?2",
    )?;
    let mut vector = conn.prepare("SELECT content, ?1 FROM qa_chunks WHERE id = ?1")?;
    Ok(sessions
        .map(|(session, nearest)| {
            let session_id = &session.session_id;
            let text = hits.sessions.get(session_id).and_then(|hit| {
                let best = params![session_id, hit.best_row];
                lookup(&mut ranged, best, session_id)
                    .or_else(|| lookup(&mut legacy, best, session_id))
                    .or_else(|| {
                        lookup(&mut snippet, params![fts_query?, hit.first_row], session_id)
                    })
            });
            let (excerpt, chunk_id) = text
                .or_else(|| lookup(&mut vector, [nearest?], session_id))
                .unwrap_or_default();
            SearchResult {
                session,
                excerpt,
                chunk_id,
            }
        })
        .collect())
}
