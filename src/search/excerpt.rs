use crate::turn;
use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, Statement, ToSql, params};
use std::collections::HashMap;
use std::mem;
use tracing::warn;

use super::{KeywordQuery, SearchResult, SessionData, TextHits};

const PREVIEW_BYTES: usize = 512;
const HALF: usize = (PREVIEW_BYTES - 3) / 2;
const MAX_EXCERPT_BYTES: usize = 4096;

fn filter_focus(text: &str, message: Option<&str>, terms: &[String]) -> Option<(usize, usize)> {
    let (body, offset) = message
        .and_then(|body| text.find(body).map(|at| (body, at)))
        .unwrap_or((text, 0));
    let folded = body.to_ascii_lowercase();
    terms
        .iter()
        .filter_map(|term| folded.find(term).map(|at| (at, term)))
        .max_by_key(|&(at, term)| (folded.rfind(term) == Some(at), term.len()))
        .map(|(at, term)| (offset + at, term.len()))
}

fn preview(text: String, focus: Option<(usize, usize)>) -> String {
    if text.len() <= PREVIEW_BYTES {
        return text;
    }
    if let Some((at, len)) = focus
        && at + len > HALF
        && at < text.len() - HALF
    {
        let width = len.clamp(PREVIEW_BYTES - 6, MAX_EXCERPT_BYTES - 6);
        let start = text.ceil_char_boundary(
            at.saturating_sub(width.saturating_sub(len) / 2)
                .min(text.len() - width),
        );
        let end = text.floor_char_boundary((start + width).min(text.len()));
        let prefix = if start > 0 { "..." } else { "" };
        let suffix = if end < text.len() { "..." } else { "" };
        return format!("{prefix}{}{suffix}", &text[start..end]);
    }
    let head = &text[..text.floor_char_boundary(HALF)];
    let tail = &text[text.ceil_char_boundary(text.len() - HALF)..];
    format!("{head}...{tail}")
}

pub(super) fn search_results(
    conn: &Connection,
    queries: &[KeywordQuery],
    hits: &TextHits,
    sessions: impl ExactSizeIterator<Item = (SessionData, Option<i64>)>,
) -> Result<Vec<SearchResult>> {
    if sessions.len() == 0 {
        return Ok(Vec::new());
    }
    let single = sessions.len() == 1;
    let mut ranged = conn.prepare(
        "SELECT min(id), count(*), content FROM qa_chunks
         WHERE session_id = ?1 AND ?2 BETWEEN src_rowid_lo AND src_rowid_hi
         HAVING min(src_rowid_lo) = max(src_rowid_lo) AND min(src_rowid_hi) = max(src_rowid_hi)",
    )?;
    let mut snippet = conn.prepare(
        "SELECT snippet(messages, 2, ?3, ?3, ?4, ?5) \
               FROM messages WHERE text MATCH ?1 AND rowid = ?2",
    )?;
    let mut message = conn.prepare("SELECT text FROM messages WHERE rowid = ?1")?;
    let mut chunk_text = conn.prepare("SELECT content FROM qa_chunks WHERE id = ?1")?;
    let mut endings = HashMap::<String, Vec<usize>>::new();
    let mut results: Vec<_> = sessions
        .enumerate()
        .map(|(index, (session, nearest))| {
            let session_id = &session.session_id;
            let hit = hits.sessions.get(session_id);
            let unreadable = |error: rusqlite::Error| {
                warn!(target: "recall::search", %error, session_id, "snippet extraction failed");
                None
            };
            let lookup = |stmt: &mut Statement<'_>, args: &[&dyn ToSql]| -> Option<String> {
                stmt.query_row(args, |row| row.get(0))
                    .optional()
                    .unwrap_or_else(unreadable)
            };
            let (body, anchor): (Option<String>, Option<i64>) = match hit {
                Some(hit) => ranged
                    .query_row((session_id, hit.row), |r| {
                        let body = if r.get::<_, i64>(1)? == 1 {
                            r.get(2).map(Some).unwrap_or_else(unreadable)
                        } else {
                            None
                        };
                        Ok((body, r.get(0)?))
                    })
                    .optional()?
                    .unwrap_or_default(),
                None => (None, None),
            };
            let text = hit.and_then(|matched| {
                let query = &queries[matched.branch];
                let (text, chunk) = match (body, query) {
                    (Some(text), _) => (text, anchor),
                    (None, KeywordQuery::Fts(expr)) => {
                        let args = params![expr, matched.row, "**", "...", 20];
                        return lookup(&mut snippet, args).map(|s| (s, None));
                    }
                    (None, KeywordQuery::Filter { .. }) => {
                        (lookup(&mut message, params![matched.row])?, None)
                    }
                };
                let complete_chunk = chunk.is_some() && text.len() <= MAX_EXCERPT_BYTES;
                if text.len() <= PREVIEW_BYTES || (single && complete_chunk) {
                    return Some((text, chunk));
                }

                let focus = match query {
                    KeywordQuery::Filter { terms, .. } => {
                        let body = chunk.and_then(|_| lookup(&mut message, params![matched.row]));
                        filter_focus(&text, body.as_deref(), terms)
                    }
                    KeywordQuery::Fts(_) => None,
                };
                let (at, len) = if let Some(focus) = focus {
                    focus
                } else {
                    let expr = query.snippet_query();
                    let args = params![expr.as_ref(), matched.row, "", "", 64];
                    let passage = lookup(&mut snippet, args)?;
                    let Some(at) = text.find(&passage) else {
                        return Some((passage, chunk));
                    };
                    (at, passage.len())
                };
                if complete_chunk && at + len <= HALF {
                    let tail = &text[text.ceil_char_boundary(text.len() - HALF)..];
                    endings.entry(tail.to_owned()).or_default().push(index);
                    return Some((text, chunk));
                }
                Some((preview(text, Some((at, len))), chunk))
            });
            let (excerpt, chunk_id) = text
                .or_else(|| {
                    lookup(&mut chunk_text, params![nearest?]).map(|s| (preview(s, None), nearest))
                })
                .unwrap_or_default();
            let turn = match chunk_id.or(anchor) {
                Some(id) => turn::reference(conn, session_id, id)?,
                None => None,
            };
            Ok(SearchResult {
                session,
                excerpt,
                chunk_id,
                turn,
            })
        })
        .collect::<Result<_>>()?;
    for group in endings.values() {
        preview_replies(&mut results, group);
    }
    Ok(results)
}

fn preview_replies(results: &mut [SearchResult], group: &[usize]) {
    let first = &results[group[0]].excerpt;
    let common = group[1..]
        .iter()
        .map(|&i| {
            first
                .bytes()
                .rev()
                .zip(results[i].excerpt.bytes().rev())
                .take_while(|(a, b)| a == b)
                .count()
        })
        .min()
        .unwrap_or(0);
    for &i in group {
        let text = &mut results[i].excerpt;
        let difference = text.len() - common;
        if common > HALF && difference > HALF {
            let start = text.floor_char_boundary(difference + HALF / 4);
            let end = text.ceil_char_boundary(text.len() - HALF / 4);
            text.replace_range(start..end, "...");
        }
        *text = preview(mem::take(text), None);
    }
}
