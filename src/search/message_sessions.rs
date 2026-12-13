use crate::fts_query::KeywordQuery;
use std::{collections::HashMap, slice};

use rusqlite::Connection;

use crate::db::json_ids;

pub(super) struct TextHit {
    pub(super) rank: f64,
    pub(super) best_row: i64,
    pub(super) first_row: i64,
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

    fn record(&mut self, id: &str, rowid: i64, rank: f64) {
        if let Some(hit) = self.sessions.get_mut(id) {
            hit.first_row = hit.first_row.min(rowid);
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
                },
            );
        }
    }

    pub(super) fn record_error(&mut self, error: rusqlite::Error) {
        self.errors += 1;
        self.first_error.get_or_insert(error);
    }

    pub(super) fn matches(conn: &Connection, query: &KeywordQuery) -> Self {
        let mut hits = Self::default();
        if let Err(error) = hits.read_matches(conn, query) {
            hits.record_error(error);
        }
        hits
    }

    fn read_matches(&mut self, conn: &Connection, query: &KeywordQuery) -> rusqlite::Result<()> {
        let filter_sql;
        let (sql, args) = match query {
            KeywordQuery::Fts(expr) => (
                "SELECT rowid, rank, session_id FROM messages WHERE text MATCH ?",
                slice::from_ref(expr),
            ),
            KeywordQuery::Filter {
                predicate, params, ..
            } => {
                filter_sql = format!(
                    "SELECT rowid, coalesce(rank, -1.0), session_id FROM messages WHERE {predicate}"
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
                Ok(Some(id)) => self.record(id, rowid, rank),
                Ok(None) => self.has_null_id = true,
                Err(_) => self.not_text_ids += 1,
            }
        }
        Ok(())
    }
}
