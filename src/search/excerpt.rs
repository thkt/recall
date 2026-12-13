use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, Params, Statement, params};
use tracing::warn;

use super::{KeywordQuery, SearchResult, SessionData, TextHits};
use crate::indexer::FRAGMENT_BYTES;

fn filtered_excerpt(text: String, terms: &[String]) -> String {
    if text.len() <= FRAGMENT_BYTES {
        return text;
    }
    let folded = text.to_ascii_lowercase();
    let at = terms.iter().find_map(|term| folded.find(term)).unwrap_or(0);
    let width = FRAGMENT_BYTES - 6;
    let start = text.ceil_char_boundary(at.saturating_sub(width / 2).min(text.len() - width));
    let end = text.floor_char_boundary((start + width).min(text.len()));
    let prefix = if start > 0 { "..." } else { "" };
    let suffix = if end < text.len() { "..." } else { "" };
    format!("{prefix}{}{suffix}", &text[start..end])
}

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
    query: &KeywordQuery,
    hits: &TextHits,
    sessions: impl ExactSizeIterator<Item = (SessionData, Option<i64>)>,
) -> Result<Vec<SearchResult>> {
    if sessions.len() == 0 {
        return Ok(Vec::new());
    }
    let mut ranged = conn.prepare(
        "SELECT MAX(c.content), c.id FROM qa_chunks c \
        WHERE c.session_id = ?1 AND ?2 BETWEEN c.src_rowid_lo AND c.src_rowid_hi \
        HAVING COUNT(*) = 1",
    )?;
    let fts_query = query.fts();
    let mut snippet = conn.prepare(if fts_query.is_some() {
        "SELECT snippet(messages, 2, '**', '**', '...', 20), NULL \
               FROM messages WHERE text MATCH ?1 AND rowid = ?2"
    } else {
        "SELECT text, NULL FROM messages WHERE rowid = ?2"
    })?;
    let mut vector = conn.prepare("SELECT content, ?1 FROM qa_chunks WHERE id = ?1")?;
    Ok(sessions
        .map(|(session, nearest)| {
            let session_id = &session.session_id;
            let text = hits.sessions.get(session_id).and_then(|hit| {
                let best = params![session_id, hit.best_row];
                lookup(&mut ranged, best, session_id).or_else(|| {
                    let (text, _) =
                        lookup(&mut snippet, params![fts_query, hit.first_row], session_id)?;
                    let excerpt = match query {
                        KeywordQuery::Fts(_) => text,
                        KeywordQuery::Filter { terms, .. } => filtered_excerpt(text, terms),
                    };
                    Some((excerpt, None))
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
