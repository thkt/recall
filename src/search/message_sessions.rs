use crate::fts_query::KeywordQuery;
use std::collections::HashMap;

use itertools::Itertools;
use rusqlite::Connection;

use crate::db::json_ids;

#[derive(Clone, Copy)]
pub(super) struct Match {
    pub(super) row: i64,
    pub(super) branch: usize,
}

pub(super) struct TextHit {
    pub(super) rank: f64,
    pub(super) best: Match,
    pub(super) first: Match,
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
        let matched = Match { row: rowid, branch };
        if let Some(hit) = self.sessions.get_mut(id) {
            if rowid < hit.first.row {
                hit.first = matched;
            }
            if super::earlier_keyword_hit(rank, &rowid, hit.rank, &hit.best.row) {
                hit.rank = rank;
                hit.best = matched;
            }
        } else {
            self.sessions.insert(
                id.to_owned(),
                TextHit {
                    rank,
                    best: matched,
                    first: matched,
                },
            );
        }
    }

    pub(super) fn record_error(&mut self, error: rusqlite::Error) {
        self.errors += 1;
        self.first_error.get_or_insert(error);
    }

    pub(super) fn matches(conn: &Connection, queries: &[KeywordQuery]) -> Self {
        let mut hits = Self::default();
        let result = if queries.len() > 1 && queries.iter().any(|q| !q.ranked()) {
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
            let sql = format!("SELECT rowid, -1.0, session_id, CASE {cases} END FROM messages");
            hits.read_matches(conn, &sql, &args)
        } else {
            queries.iter().enumerate().try_for_each(|(branch, query)| {
                let (predicate, params) = query.condition();
                let sql = format!("SELECT rowid, coalesce(rank, -1.0), session_id, {branch} FROM messages WHERE {predicate}");
                hits.read_matches(conn, &sql, params)
            })
        };
        if let Err(error) = result {
            hits.record_error(error);
        }
        hits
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

    fn condition(&self) -> (&str, impl Iterator<Item = &String>) {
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
