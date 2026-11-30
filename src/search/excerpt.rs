use std::collections::HashMap;

use anyhow::Result;
use rusqlite::{Connection, OptionalExtension};
use tracing::warn;

use super::{SearchResult, SessionData, TextHits};

fn row_or_default<T>(result: rusqlite::Result<T>, session_id: &str) -> Option<T> {
    result.optional().unwrap_or_else(|error| {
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
    let mut rowid_match_stmt = conn.prepare(
        "SELECT c.id, MAX(c.content) FROM qa_chunks c \
        WHERE c.session_id = ?1 AND c.src_rowid_lo IS NOT NULL \
          AND ?2 BETWEEN c.src_rowid_lo AND c.src_rowid_hi HAVING COUNT(*) = 1",
    )?;
    let mut instr_match_stmt = conn.prepare(
        "SELECT MAX(c.content) FROM qa_chunks c \
        WHERE c.session_id = ?1 AND c.src_rowid_lo IS NULL \
          AND instr(c.content, (SELECT text FROM messages WHERE rowid = ?2)) > 0 \
        HAVING COUNT(*) = 1",
    )?;
    let mut snippet_stmt = conn.prepare(
        "SELECT snippet(messages, 2, '**', '**', '...', 20) \
               FROM messages WHERE messages MATCH ?1 AND rowid = ?2",
    )?;
    let mut vec_chunk_stmt = conn.prepare("SELECT content FROM qa_chunks WHERE id = ?1")?;
    let mut excerpt_of = |sid: &str| -> (String, Option<i64>) {
        if let Some(hit) = hits.sessions.get(sid) {
            let rowid = hit.best_row;
            if let Some((chunk_id, content)) = row_or_default(
                rowid_match_stmt.query_row(rusqlite::params![sid, rowid], |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
                }),
                sid,
            ) {
                return (content, Some(chunk_id));
            }
            if let Some(content) = row_or_default(
                instr_match_stmt.query_row(rusqlite::params![sid, rowid], |row| row.get(0)),
                sid,
            ) {
                return (content, None);
            }
            if let Some(fts_query) = fts_query
                && let Some(snippet) = row_or_default(
                    snippet_stmt.query_row(rusqlite::params![fts_query, hit.first_row], |row| {
                        row.get(0)
                    }),
                    sid,
                )
            {
                return (snippet, None);
            }
        }
        if let Some(&chunk_id) = vec_chunks.get(sid)
            && let Some(content) = row_or_default(
                vec_chunk_stmt.query_row(rusqlite::params![chunk_id], |row| row.get(0)),
                sid,
            )
        {
            return (content, Some(chunk_id));
        }
        (String::new(), None)
    };
    Ok(sessions
        .into_iter()
        .map(|session| {
            let (excerpt, chunk_id) = excerpt_of(&session.session_id);
            SearchResult {
                session,
                excerpt,
                chunk_id,
            }
        })
        .collect())
}
