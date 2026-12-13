use crate::fts_query::KeywordQuery;
use std::{collections::HashMap, slice};

use rusqlite::Connection;

use crate::db::json_ids;

pub(super) struct TextHit {
    pub(super) rank: f64,
    pub(super) best_row: i64,
    pub(super) first_row: i64,
    pub(super) first_branch: usize,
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
        if let Some(hit) = self.sessions.get_mut(id) {
            if rowid < hit.first_row {
                hit.first_row = rowid;
                hit.first_branch = branch;
            }
            if super::earlier_keyword_hit(rank, &rowid, hit.rank, &hit.best_row) {
                hit.rank = rank;
                hit.best_row = rowid;
            }
        } else {
            self.sessions.insert(
                id.to_owned(),
                TextHit {
                    rank,
                    best_row: rowid,
                    first_row: rowid,
                    first_branch: branch,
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
        for (branch, query) in queries.iter().enumerate() {
            if let Err(error) = hits.read_matches(conn, query, branch) {
                hits.record_error(error);
                break;
            }
        }
        hits
    }

    fn read_matches(
        &mut self,
        conn: &Connection,
        query: &KeywordQuery,
        branch: usize,
    ) -> rusqlite::Result<()> {
        let filter_sql;
        let (sql, args) = match query {
            KeywordQuery::Fts(expr) => (
                "SELECT rowid, rank, session_id, 0 FROM messages WHERE text MATCH ?",
                slice::from_ref(expr),
            ),
            KeywordQuery::Alternatives { cases, params, .. } => {
                filter_sql = format!(
                    "SELECT rowid, -1.0, session_id, CASE {cases} END AS matched_branch \
                    FROM messages WHERE matched_branch IS NOT NULL"
                );
                (filter_sql.as_str(), params.as_slice())
            }
            KeywordQuery::Filter {
                predicate, params, ..
            } => {
                filter_sql = format!(
                    "SELECT rowid, coalesce(rank, -1.0), session_id, 0 FROM messages WHERE {predicate}"
                );
                (filter_sql.as_str(), params.as_slice())
            }
        };
        let mut stmt = conn.prepare(sql)?;
        let mut rows = stmt.query(rusqlite::params_from_iter(args))?;
        while let Some(row) = rows.next()? {
            let rowid = row.get(0)?;
            let rank = row.get(1)?;
            match row.get_ref(2)?.as_str_or_null() {
                Ok(Some(id)) => {
                    self.record(id, rowid, rank, branch + row.get::<_, u16>(3)? as usize)
                }
                Ok(None) => self.has_null_id = true,
                Err(_) => self.not_text_ids += 1,
            }
        }
        Ok(())
    }
}
