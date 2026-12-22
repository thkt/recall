use rusqlite::Connection;
use tracing::debug;

use crate::db::{message_tail, read_scalar};
use crate::fts_query::{KeywordQuery, fts_quote, has_trigram, is_word};

const MAX_CLAUSE_TERMS: usize = 16;
const MAX_NARROWED_TERMS: usize = 256;

struct Candidates {
    size: i64,
    selects: Vec<&'static str>,
    params: Vec<String>,
}

pub(super) fn narrow_scan(conn: &Connection, query: &KeywordQuery) -> KeywordQuery {
    let mut query = query.clone();
    if let KeywordQuery::Filter {
        ranked: None,
        clauses,
        predicate,
        params,
        ..
    } = &mut query
        && params.len() <= MAX_NARROWED_TERMS
    {
        match smallest_candidates(conn, clauses) {
            Ok(Some(mut candidates)) => {
                let rows = candidates.selects.join(" UNION ALL ");
                *predicate = format!("rowid IN ({rows}) AND ({predicate})");
                candidates.params.append(params);
                *params = candidates.params;
            }
            Ok(None) => {}
            Err(error) => debug!(%error, "short terms are matched by reading every message"),
        }
    }
    query
}

fn smallest_candidates(
    conn: &Connection,
    clauses: &[Vec<String>],
) -> rusqlite::Result<Option<Candidates>> {
    let messages = read_scalar::<Option<i64>>(
        conn,
        "SELECT max(id) FROM messages_content WHERE EXISTS (
            SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_messages_tail'
         )",
        [],
    )?;
    let Some(mut limit) = messages else {
        return Ok(None);
    };
    conn.execute_batch(
        "CREATE VIRTUAL TABLE IF NOT EXISTS temp.trigram_counts USING fts5vocab(main, messages, row);
         CREATE VIRTUAL TABLE IF NOT EXISTS temp.trigram_uses USING fts5vocab(main, messages, instance);",
    )?;
    let mut smallest = None;
    for clause in clauses {
        if let Some(candidates) = clause_candidates(conn, clause, limit)? {
            limit = candidates.size;
            smallest = Some(candidates);
        }
    }
    Ok(smallest)
}

fn clause_candidates(
    conn: &Connection,
    clause: &[String],
    limit: i64,
) -> rusqlite::Result<Option<Candidates>> {
    let mut candidates = Candidates {
        size: 0,
        selects: Vec::new(),
        params: Vec::new(),
    };
    if clause.len() > MAX_CLAUSE_TERMS {
        return Ok(None);
    }
    for term in clause {
        let left = limit - candidates.size;
        if has_trigram(term) {
            let phrase = fts_quote(term);
            candidates.size += read_scalar::<i64>(
                conn,
                "SELECT count(*) FROM (SELECT 1 FROM messages WHERE text MATCH ?1 LIMIT ?2 + 1)",
                (&phrase, left),
            )?;
            candidates
                .selects
                .push("SELECT rowid FROM messages WHERE text MATCH ?");
            candidates.params.push(phrase);
        } else if let Some((first, end)) = trigram_range(term) {
            candidates.size += count_uses(conn, &first, &end, left)?;
            candidates.selects.push(concat!(
                "SELECT doc FROM temp.trigram_uses WHERE term >= ? AND term < ? AND col = 'text'
                 UNION ALL SELECT id FROM messages_content WHERE ",
                message_tail!(),
                " IS NULL OR ",
                message_tail!(),
                " LIKE '%' || ? || '%'"
            ));
            candidates.params.extend([first.clone(), end, first]);
        } else {
            return Ok(None);
        }
        if candidates.size > limit {
            return Ok(None);
        }
    }
    Ok(Some(candidates))
}

fn trigram_range(term: &str) -> Option<(String, String)> {
    if !is_word(term) {
        return None;
    }
    let first = term.to_ascii_lowercase();
    let mut end = first.clone();
    let last = end.pop()?;
    end.push(char::from_u32(u32::from(last) + 1)?);
    Some((first, end))
}

fn count_uses(conn: &Connection, first: &str, end: &str, limit: i64) -> rusqlite::Result<i64> {
    let mut stmt =
        conn.prepare("SELECT cnt FROM temp.trigram_counts WHERE term >= ? AND term < ?")?;
    let mut rows = stmt.query([first, end])?;
    let mut uses = 0;
    while uses <= limit
        && let Some(row) = rows.next()?
    {
        uses += row.get::<_, i64>(0)?;
    }
    Ok(uses)
}

#[cfg(test)]
mod tests;
