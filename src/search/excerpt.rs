use crate::db::turn_digest;
use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, Params, Statement, params};
use std::collections::HashMap;
use std::mem;
use tracing::warn;

use super::{KeywordQuery, SearchResult, SessionData, TextHits};

const PREVIEW_BYTES: usize = 512;
const HALF: usize = (PREVIEW_BYTES - 3) / 2;
const MAX_EXCERPT_BYTES: usize = 4096;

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
    let single = sessions.len() == 1;
    let mut ranged = conn.prepare(
        "SELECT MAX(c.content), c.id FROM qa_chunks c \
        WHERE c.session_id = ?1 AND ?2 BETWEEN c.src_rowid_lo AND c.src_rowid_hi \
        HAVING COUNT(*) = 1",
    )?;
    let mut snippet = conn.prepare(
        "SELECT snippet(messages, 2, ?3, ?3, ?4, ?5), NULL \
               FROM messages WHERE text MATCH ?1 AND rowid = ?2",
    )?;
    let mut message = conn.prepare("SELECT text, NULL FROM messages WHERE rowid = ?1")?;
    let mut vector = conn.prepare("SELECT content, ?1 FROM qa_chunks WHERE id = ?1")?;
    let mut anchor = conn.prepare(
        "SELECT min(id), min(src_rowid_lo), min(src_rowid_hi) FROM qa_chunks
         WHERE session_id = ?1 AND (id = ?2 OR ?3 BETWEEN src_rowid_lo AND src_rowid_hi)
           AND src_rowid_lo IS NOT NULL AND src_rowid_hi IS NOT NULL
         HAVING min(src_rowid_lo) = max(src_rowid_lo) AND min(src_rowid_hi) = max(src_rowid_hi)",
    )?;
    let mut endings = HashMap::<String, Vec<usize>>::new();
    let mut results: Vec<_> = sessions
        .enumerate()
        .map(|(index, (session, nearest))| {
            let session_id = &session.session_id;
            let text = hits.sessions.get(session_id).and_then(|hit| {
                let best = params![session_id, hit.best.row];
                let (matched, (text, chunk)) = match lookup(&mut ranged, best, session_id) {
                    Some((body, id)) if single && body.len() <= MAX_EXCERPT_BYTES => {
                        return Some((body, id));
                    }
                    Some(range) => (hit.best, range),
                    None => {
                        let first = hit.first;
                        if let KeywordQuery::Fts(expr) = &queries[first.branch] {
                            return lookup(
                                &mut snippet,
                                params![expr, first.row, "**", "...", 20],
                                session_id,
                            );
                        }
                        (first, lookup(&mut message, [first.row], session_id)?)
                    }
                };
                if text.len() <= PREVIEW_BYTES {
                    return Some((text, chunk));
                }
                let mut compact = |text: String, at: usize, len: usize| {
                    if chunk.is_some() && at + len <= HALF && text.len() <= MAX_EXCERPT_BYTES {
                        let tail = &text[text.ceil_char_boundary(text.len() - HALF)..];
                        endings.entry(tail.to_owned()).or_default().push(index);
                        return text;
                    }
                    preview(text, Some((at, len)))
                };
                let query = &queries[matched.branch];
                if let KeywordQuery::Filter { terms, .. } = query {
                    let message_body =
                        chunk.and_then(|_| lookup(&mut message, [matched.row], session_id));
                    let (body, offset) = message_body
                        .as_ref()
                        .and_then(|(body, _)| text.find(body).map(|at| (body, at)))
                        .unwrap_or((&text, 0));
                    let folded = body.to_ascii_lowercase();
                    if let Some((at, term)) = terms
                        .iter()
                        .filter_map(|term| folded.find(term).map(|at| (at, term)))
                        .max_by_key(|&(at, term)| (folded.rfind(term) == Some(at), term.len()))
                    {
                        return Some((compact(text, offset + at, term.len()), chunk));
                    }
                }
                let expr = query.snippet_query();
                let args = params![expr.as_ref(), matched.row, "", "", 64];
                let (passage, _) = lookup(&mut snippet, args, session_id)?;
                let excerpt = match text.find(&passage) {
                    Some(at) => compact(text, at, passage.len()),
                    None => passage,
                };
                Some((excerpt, chunk))
            });
            let (excerpt, chunk_id) = text
                .or_else(|| {
                    lookup(&mut vector, [nearest?], session_id)
                        .map(|(s, id)| (preview(s, None), id))
                })
                .unwrap_or_default();
            let row = hits.sessions.get(session_id).map(|hit| hit.first.row);
            let args = (session_id, chunk_id, row.filter(|_| chunk_id.is_none()));
            let range: Option<(i64, i64, i64)> =
                anchor.query_row(args, |r| r.try_into()).optional()?;
            let turn = match range {
                Some((id, lo, hi)) => {
                    turn_digest(conn, session_id, &(lo..=hi))?.map(|digest| (id, digest))
                }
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
