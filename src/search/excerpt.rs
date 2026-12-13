use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, Params, Statement, params};
use tracing::warn;

use super::{KeywordQuery, SearchResult, SessionData, TextHits};
use crate::indexer::FRAGMENT_BYTES;

fn filtered_excerpt(text: String, terms: &[String]) -> Option<String> {
    if text.len() <= FRAGMENT_BYTES {
        return Some(text);
    }
    let folded = text.to_ascii_lowercase();
    let (at, len) = terms
        .iter()
        .find_map(|term| folded.find(term).map(|at| (at, term.len())))?;
    let width = FRAGMENT_BYTES - 6;
    let start = text.ceil_char_boundary(
        at.saturating_sub(width.saturating_sub(len) / 2)
            .min(text.len() - width),
    );
    let end = text.floor_char_boundary((start + width).min(text.len()));
    let prefix = if start > 0 { "..." } else { "" };
    let suffix = if end < text.len() { "..." } else { "" };
    Some(format!("{prefix}{}{suffix}", &text[start..end]))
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
    queries: &[KeywordQuery],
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
    let mut snippet = conn.prepare(
        "SELECT snippet(messages, 2, '**', '**', '...', 20), NULL \
               FROM messages WHERE text MATCH ?1 AND rowid = ?2",
    )?;
    let mut message = conn.prepare("SELECT text, NULL FROM messages WHERE rowid = ?1")?;
    let mut vector = conn.prepare("SELECT content, ?1 FROM qa_chunks WHERE id = ?1")?;
    Ok(sessions
        .map(|(session, nearest)| {
            let session_id = &session.session_id;
            let text = hits.sessions.get(session_id).and_then(|hit| {
                let best = params![session_id, hit.best_row];
                lookup(&mut ranged, best, session_id).or_else(|| {
                    let query = match queries {
                        [single] => single,
                        _ => &queries[hit.first_branch],
                    };
                    if let Some(terms) = query.terms(hit.first_branch) {
                        let (text, _) = lookup(&mut message, [hit.first_row], session_id)?;
                        if let Some(excerpt) = filtered_excerpt(text, terms) {
                            return Some((excerpt, None));
                        }
                    }
                    lookup(
                        &mut snippet,
                        params![
                            query.snippet_query(hit.first_branch).as_ref(),
                            hit.first_row
                        ],
                        session_id,
                    )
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
