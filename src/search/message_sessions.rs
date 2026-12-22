use crate::fts_query::KeywordQuery;
use std::collections::HashMap;

use rusqlite::{Connection, limits::Limit, types::ValueRef};

use super::short_terms::narrow_scan;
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

    pub(super) fn collect_matches(
        &mut self,
        conn: &Connection,
        queries: &[KeywordQuery],
        question: Option<&str>,
    ) {
        let ranked = queries.iter().all(KeywordQuery::ranked);
        let narrowed;
        let queries = if let [query] = queries
            && !ranked
            && question.is_none()
        {
            narrowed = [narrow_scan(conn, query)];
            &narrowed[..]
        } else {
            queries
        };
        let question = question.map(|text| narrow_scan(conn, &KeywordQuery::literal(text)));
        let shared = ranked && queries.len() > 1 && question.is_some();
        let (scope, values) = question
            .as_ref()
            .map(|q| q.reply_scope(ranked, shared))
            .unwrap_or_default();
        let result = if queries.len() > 1 && (!ranked || shared) {
            self.batched_matches(conn, queries, &scope, &values, ranked)
        } else {
            queries.iter().enumerate().try_for_each(|(branch, query)| {
                let (predicate, params) = query.condition();
                let sql = format!("SELECT rowid, coalesce(rank, -1.0), session_id, {branch} FROM messages WHERE {predicate}{scope}");
                self.read_matches(conn, &sql, params.chain(values.iter().copied()))
            })
        };
        if let Err(error) = result {
            self.errors += 1;
            self.first_error.get_or_insert(error);
        }
    }

    pub(super) fn collect_turns(
        &mut self,
        conn: &Connection,
        terms: &[KeywordQuery],
    ) -> rusqlite::Result<()> {
        let anchor = narrow_scan(conn, &terms[0]);
        let (anchor, values) = anchor.condition();
        let mut args = values.collect::<Vec<_>>();
        let mut hits = vec!["SELECT id, 1 AS mask, score FROM anchor".to_owned()];
        let mut short = Vec::new();
        for (i, term) in terms.iter().enumerate().skip(1) {
            let (predicate, params) = term.condition();
            args.extend(params);
            if term.ranked() {
                hits.push(format!(
                    "SELECT rowid, 1 << {i}, rank FROM messages WHERE {predicate}"
                ));
            } else if short.is_empty() && i + 1 == terms.len() {
                hits.push(format!(
                    "SELECT rowid, 1 << {i}, 0.0 FROM scoped WHERE {predicate}"
                ));
            } else {
                short.push(format!("(({predicate}) << {i})"));
            }
        }
        if !short.is_empty() {
            let mask = short.join(" | ");
            hits.push(format!("SELECT rowid, {mask}, 0.0 FROM scoped"));
        }
        let hits = hits.join(" UNION ALL ");
        let all = (1 << terms.len()) - 1;
        let sql = format!(
            "WITH anchor AS MATERIALIZED (
                SELECT rowid AS id, session_id, coalesce(rank, 0.0) AS score FROM messages WHERE {anchor}
            ), scoped AS NOT MATERIALIZED (
                SELECT id AS rowid, c2 AS text
                FROM messages_content WHERE c0 IN (SELECT session_id FROM anchor)
            ), hits AS ({hits})
            SELECT id, sum(mask), sum(score) FROM hits GROUP BY id HAVING sum(mask) > 0"
        );
        let mut stmt = conn.prepare(&sql)?;
        let mut rows = stmt.query(rusqlite::params_from_iter(args))?;
        let mut matches = HashMap::new();
        let mut anchors = Vec::new();
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            let mask: u32 = row.get(1)?;
            if mask & 1 != 0 {
                anchors.push(id);
            }
            matches.insert(id, (mask, row.get::<_, f64>(2)?));
        }
        if anchors.is_empty() {
            return Ok(());
        }
        let mut stmt = conn.prepare(
            "SELECT id, session_id, question FROM (
                SELECT id, c0 AS session_id, c1 AS role, max(id) FILTER (WHERE c1 = 'user')
                    OVER (PARTITION BY c0 ORDER BY id ROWS UNBOUNDED PRECEDING) AS question
                FROM messages_content WHERE c0 IN (
                    SELECT c0 FROM messages_content WHERE id IN (SELECT value FROM json_each(?))
                )
            ) WHERE role = 'assistant' AND question IS NOT NULL",
        )?;
        let mut rows = stmt.query([json_ids(anchors.iter())])?;
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            if let Some(&(reply, score)) = matches.get(&id)
                && let Some(&(question, rank)) = matches.get(&row.get::<_, i64>(2)?)
                && question | reply == all
            {
                let score = rank + score;
                let rank = if score == 0.0 { -1.0 } else { score };
                self.record_match(row.get_ref(1)?, id, rank, reply.trailing_zeros() as usize);
            }
        }
        Ok(())
    }

    fn batched_matches(
        &mut self,
        conn: &Connection,
        queries: &[KeywordQuery],
        scope: &str,
        values: &[&String],
        ranked: bool,
    ) -> rusqlite::Result<()> {
        let max_terms = if ranked {
            conn.limit(Limit::SQLITE_LIMIT_COMPOUND_SELECT)?.min(32) as usize
        } else {
            256
        };
        let max_params = conn.limit(Limit::SQLITE_LIMIT_VARIABLE_NUMBER)? as usize;
        let mut branches = queries.iter().enumerate().peekable();
        while branches.peek().is_some() {
            let mut parts = Vec::new();
            let mut args = Vec::new();
            while let Some(&(branch, query)) = branches.peek() {
                let (predicate, params) = query.condition();
                if !parts.is_empty()
                    && (parts.len() == max_terms
                        || values.len() + args.len() + params.clone().count() > max_params)
                {
                    break;
                }
                branches.next();
                args.extend(params);
                parts.push(if ranked {
                    format!("SELECT rowid, coalesce(rank, -1.0), session_id, {branch} FROM messages WHERE {predicate} AND role = 'assistant' AND +rowid IN replies")
                } else if query.ranked() {
                    format!("WHEN rowid IN (SELECT rowid FROM messages WHERE {predicate}) THEN {branch}")
                } else {
                    format!("WHEN {predicate} THEN {branch}")
                });
            }
            if ranked {
                let sql = format!("{scope}{}", parts.join(" UNION ALL "));
                self.read_matches(conn, &sql, values.iter().chain(&args))?;
            } else {
                let cases = parts.join(" ");
                let sql = format!(
                    "SELECT rowid, -1.0, session_id, CASE {cases} END FROM messages WHERE 1{scope}"
                );
                self.read_matches(conn, &sql, args.iter().chain(values))?;
            }
        }
        Ok(())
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
            self.record_match(row.get_ref(2)?, rowid, rank, branch as usize);
        }
        Ok(())
    }

    fn record_match(&mut self, session: ValueRef<'_>, rowid: i64, rank: f64, branch: usize) {
        match session.as_str_or_null() {
            Ok(Some(id)) => self.record(id, rowid, rank, branch),
            Ok(None) => self.has_null_id = true,
            Err(_) => self.not_text_ids += 1,
        }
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
