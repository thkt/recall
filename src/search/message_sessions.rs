use crate::fts_query::KeywordQuery;
use std::collections::HashMap;

use itertools::Itertools;
use rusqlite::{Connection, limits::Limit};

use crate::db::json_ids;

pub(super) struct TextHit {
    pub(super) rank: f64,
    pub(super) row: i64,
    pub(super) branch: usize,
}

#[derive(Default)]
pub(super) struct TextHits {
    pub(super) sessions: HashMap<String, TextHit>,
    has_null_id: bool,
    pub(super) not_text_ids: usize,
    pub(super) first_error: Option<rusqlite::Error>,
    pub(super) errors: usize,
}

impl TextHits {
    pub(super) fn session_ids_json(&self) -> String {
        let ids = self
            .sessions
            .keys()
            .map(Some)
            .chain(self.has_null_id.then_some(None));
        json_ids(ids)
    }

    fn record(&mut self, id: &str, rowid: i64, rank: f64, branch: usize) {
        let matched = TextHit {
            rank,
            row: rowid,
            branch,
        };
        if let Some(hit) = self.sessions.get_mut(id) {
            if super::earlier_keyword_hit(rank, &rowid, hit.rank, &hit.row) {
                *hit = matched;
            }
        } else {
            self.sessions.insert(id.to_owned(), matched);
        }
    }

    pub(super) fn record_error(&mut self, error: rusqlite::Error) {
        self.errors += 1;
        self.first_error.get_or_insert(error);
    }

    pub(super) fn matches(
        conn: &Connection,
        queries: &[KeywordQuery],
        question: Option<&str>,
    ) -> Self {
        let mut hits = Self::default();
        let ranked = queries.iter().all(KeywordQuery::ranked);
        let question = question.map(KeywordQuery::literal);
        let shared = ranked && queries.len() > 1 && question.is_some();
        let (scope, values) = question
            .as_ref()
            .map(|q| q.reply_scope(ranked, shared))
            .unwrap_or_default();
        let result = if queries.len() > 1 && !ranked {
            let mut args: Vec<&String> = Vec::new();
            let cases = queries
                .iter()
                .enumerate()
                .map(|(i, query)| {
                    let (predicate, params) = query.condition();
                    args.extend(params);
                    if query.ranked() {
                        format!(
                            "WHEN rowid IN (SELECT rowid FROM messages WHERE {predicate}) THEN {i}"
                        )
                    } else {
                        format!("WHEN {predicate} THEN {i}")
                    }
                })
                .join(" ");
            let sql = format!(
                "SELECT rowid, -1.0, session_id, CASE {cases} END FROM messages WHERE 1{scope}"
            );
            hits.read_matches(conn, &sql, args.iter().chain(&values))
        } else if shared {
            hits.ranked_replies(conn, queries, &scope, &values)
        } else {
            queries.iter().enumerate().try_for_each(|(branch, query)| {
                let (predicate, params) = query.condition();
                let sql = format!("SELECT rowid, coalesce(rank, -1.0), session_id, {branch} FROM messages WHERE {predicate}{scope}");
                hits.read_matches(conn, &sql, params.chain(values.iter().copied()))
            })
        };
        if let Err(error) = result {
            hits.record_error(error);
        }
        hits
    }

    fn ranked_replies(
        &mut self,
        conn: &Connection,
        queries: &[KeywordQuery],
        scope: &str,
        values: &[&String],
    ) -> rusqlite::Result<()> {
        let max_terms = conn.limit(Limit::SQLITE_LIMIT_COMPOUND_SELECT)?.min(32) as usize;
        let max_params = conn.limit(Limit::SQLITE_LIMIT_VARIABLE_NUMBER)? as usize;
        let mut sql = scope.to_owned();
        let mut args = values.to_vec();
        let mut terms = 0;
        for (branch, query) in queries.iter().enumerate() {
            let (predicate, params) = query.condition();
            if terms > 0 && (terms == max_terms || args.len() + params.clone().count() > max_params)
            {
                self.read_matches(conn, &sql, &args)?;
                sql.truncate(scope.len());
                args.truncate(values.len());
                terms = 0;
            }
            if terms > 0 {
                sql.push_str(" UNION ALL ");
            }
            sql.push_str(&format!("SELECT rowid, coalesce(rank, -1.0), session_id, {branch} FROM messages WHERE {predicate} AND role = 'assistant' AND +rowid IN replies"));
            args.extend(params);
            terms += 1;
        }
        self.read_matches(conn, &sql, &args)
    }

    fn read_matches(
        &mut self,
        conn: &Connection,
        sql: &str,
        args: impl IntoIterator<Item = impl rusqlite::ToSql>,
    ) -> rusqlite::Result<()> {
        let mut stmt = conn.prepare(sql)?;
        let mut rows = stmt.query(rusqlite::params_from_iter(args))?;
        while let Some(row) = rows.next()? {
            let Some(branch) = row.get::<_, Option<u32>>(3)? else {
                continue;
            };
            let rowid = row.get(0)?;
            let rank = row.get(1)?;
            match row.get_ref(2)?.as_str_or_null() {
                Ok(Some(id)) => self.record(id, rowid, rank, branch as usize),
                Ok(None) => self.has_null_id = true,
                Err(_) => self.not_text_ids += 1,
            }
        }
        Ok(())
    }
}

impl KeywordQuery {
    fn ranked(&self) -> bool {
        !matches!(self, Self::Filter { ranked: None, .. })
    }

    fn reply_scope(&self, ranked_answers: bool, shared: bool) -> (String, Vec<&String>) {
        let (predicate, params) = self.condition();
        let replies = format!(
            "WITH questions AS MATERIALIZED (
                    SELECT rowid AS id, session_id FROM messages WHERE role = 'user' AND {predicate}
                ), turns AS (
                    SELECT rowid AS id, max(rowid) FILTER (WHERE role = 'user')
                        OVER (PARTITION BY session_id ORDER BY rowid ROWS UNBOUNDED PRECEDING) AS question
                    FROM messages
                    WHERE rowid >= (SELECT min(id) FROM questions)
                      AND session_id IN (SELECT session_id FROM questions)
                )
                SELECT id FROM turns WHERE id > question AND question IN (SELECT id FROM questions)"
        );
        let sql = if shared {
            format!("WITH replies AS MATERIALIZED ({replies}) ")
        } else {
            let row = if ranked_answers { "+rowid" } else { "rowid" };
            format!(" AND role = 'assistant' AND {row} IN ({replies})")
        };
        (sql, params.collect::<Vec<_>>())
    }

    fn condition(&self) -> (&str, impl Iterator<Item = &String> + Clone) {
        let (predicate, params, ranked): (&str, &[String], _) = match self {
            Self::Fts(expr) => ("text MATCH ?", &[], Some(expr)),
            Self::Filter {
                predicate,
                params,
                ranked,
                ..
            } => (predicate, params, ranked.as_ref()),
        };
        (predicate, params.iter().chain(ranked))
    }
}
