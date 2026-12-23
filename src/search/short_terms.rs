use itertools::Itertools;
use rusqlite::{Connection, params_from_iter};
use tracing::debug;

use crate::db::{json_ids, message_tail, read_rows, read_scalar};
use crate::fts_query::{KeywordQuery, fts_quote, has_trigram, is_word};

const MAX_CLAUSE_TERMS: usize = 16;
const MAX_NARROWED_TERMS: usize = 256;
const MAX_CLAUSES_READ: usize = 3;
const MESSAGES_PER_CANDIDATE: i64 = 4;

struct Lookup {
    uses: i64,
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
        match rare_candidates(conn, clauses) {
            Ok(Some(ids)) => {
                *predicate = format!("rowid IN (SELECT value FROM json_each(?)) AND ({predicate})");
                params.insert(0, json_ids(ids.iter()));
            }
            Ok(None) => {}
            Err(error) => debug!(%error, "short terms are matched by reading every message"),
        }
    }
    query
}

fn rare_candidates(
    conn: &Connection,
    clauses: &[Vec<String>],
) -> rusqlite::Result<Option<Vec<i64>>> {
    let messages = read_scalar::<Option<i64>>(
        conn,
        "SELECT CASE WHEN EXISTS (
            SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_messages_tail'
         ) THEN (SELECT count(*) FROM messages_docsize) END",
        [],
    )?;
    let Some(messages) = messages else {
        return Ok(None);
    };
    conn.execute_batch(
        "CREATE VIRTUAL TABLE IF NOT EXISTS temp.trigram_counts USING fts5vocab(main, messages, row);
         CREATE VIRTUAL TABLE IF NOT EXISTS temp.trigram_uses USING fts5vocab(main, messages, instance);",
    )?;
    let mut lookups = Vec::new();
    let limit = messages / MESSAGES_PER_CANDIDATE;
    let mut best = messages;
    for clause in clauses {
        let budget = if clause.iter().any(|term| has_trigram(term)) {
            best
        } else {
            messages
        };
        if let Some(lookup) = clause_lookup(conn, clause, budget, limit)? {
            best = best.min(lookup.uses);
            lookups.push(lookup);
        }
    }
    lookups.sort_by_key(|lookup| lookup.uses);
    for lookup in lookups.into_iter().take(MAX_CLAUSES_READ) {
        let sql = format!(
            "SELECT DISTINCT * FROM ({}) LIMIT {limit} + 1",
            lookup.selects.join(" UNION ALL ")
        );
        let ids: Vec<i64> = read_rows(conn, &sql, params_from_iter(lookup.params), |row| {
            row.get(0)
        })?;
        let found = ids.len() as i64;
        if found <= limit {
            return Ok(Some(ids));
        }
    }
    Ok(None)
}

fn clause_lookup(
    conn: &Connection,
    clause: &[String],
    budget: i64,
    limit: i64,
) -> rusqlite::Result<Option<Lookup>> {
    let mut lookup = Lookup {
        uses: 0,
        selects: Vec::new(),
        params: Vec::new(),
    };
    if clause.len() > MAX_CLAUSE_TERMS {
        return Ok(None);
    }
    for term in clause {
        let left = budget - lookup.uses;
        if has_trigram(term) {
            let phrase = fts_quote(term);
            lookup.uses += read_scalar::<i64>(
                conn,
                "SELECT count(*) FROM (SELECT 1 FROM messages WHERE text MATCH ?1 LIMIT ?2 + 1)",
                (&phrase, left),
            )?;
            lookup
                .selects
                .push("SELECT rowid FROM messages WHERE text MATCH ?");
            lookup.params.push(phrase);
        } else if let Some((first, end)) = trigram_range(term) {
            lookup.uses += count_uses(conn, &first, &end, left)?;
            if lookup.uses > budget {
                return Ok(None);
            }
            lookup.selects.push(
                "SELECT doc FROM temp.trigram_uses WHERE term >= ? AND term < ? AND col = 'text'",
            );
            lookup.params.extend([first.clone(), end]);
            if let Some((a, b)) = first.chars().collect_tuple() {
                let upper_first = format!("{}{b}", a.to_ascii_uppercase());
                let upper_last = format!("{a}{}", b.to_ascii_uppercase());
                let upper = first.to_ascii_uppercase();
                let cap = limit.min(budget - lookup.uses);
                let tails = read_scalar::<i64>(
                    conn,
                    concat!(
                        "SELECT count(*) FROM (SELECT 1 FROM messages_content WHERE ",
                        message_tail!(),
                        " IN (?, ?, ?, ?) LIMIT ? + 1)"
                    ),
                    (&first, &upper_first, &upper_last, &upper, cap),
                )?;
                if tails > limit {
                    return Ok(None);
                }
                lookup.uses += tails;
                lookup.selects.push(concat!(
                    "SELECT id FROM messages_content WHERE ",
                    message_tail!(),
                    " IS NULL OR ",
                    message_tail!(),
                    " IN (?, ?, ?, ?)"
                ));
                lookup
                    .params
                    .extend([first, upper_first, upper_last, upper]);
            } else {
                lookup.selects.push(concat!(
                    "SELECT id FROM messages_content WHERE ",
                    message_tail!(),
                    " IS NULL OR ",
                    message_tail!(),
                    " LIKE '%' || ? || '%'"
                ));
                lookup.params.push(first);
            }
        } else {
            return Ok(None);
        }
        if lookup.uses > budget {
            return Ok(None);
        }
    }
    Ok(Some(lookup))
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
