use std::collections::HashMap;

use anyhow::Result;
use rusqlite::Connection;

use crate::db::{json_ids, read_rows, table_def};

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
}

pub(super) enum MessageSessions {
    StoredPerRow,
    RowidRanges(RangeOwners),
}

pub(super) struct RangeOwners {
    ranges: Vec<(String, i64, i64)>,
    leaders: Vec<(usize, i64)>,
}

impl RangeOwners {
    fn from_ranges(mut ranges: Vec<(String, i64, i64)>) -> Self {
        ranges.retain(|&(_, lo, hi)| lo <= hi);
        ranges.sort_unstable_by_key(|range| range.1);
        let mut leaders = Vec::with_capacity(ranges.len());
        let (mut farthest, mut best, mut second) = (0, i64::MIN, i64::MIN);
        for (i, &(_, _, end)) in ranges.iter().enumerate() {
            second = second.max(best.min(end));
            if end > best {
                (farthest, best) = (i, end);
            }
            leaders.push((farthest, second));
        }
        Self { ranges, leaders }
    }

    fn sole_owner(&self, rowid: i64) -> Option<&str> {
        let count = self.ranges.partition_point(|range| range.1 <= rowid);
        let (owner, second) = *self.leaders[..count].last()?;
        let (id, _, end) = &self.ranges[owner];
        (*end >= rowid && (count == 1 || second < rowid)).then_some(id)
    }
}

impl MessageSessions {
    pub(super) fn load(conn: &Connection) -> Result<Self> {
        if !table_def(conn, "sessions")?.is_some_and(|sql| sql.contains("message_rowid_lo")) {
            return Ok(Self::StoredPerRow);
        }
        let ranges: Option<Vec<_>> = read_rows(
            conn,
            "SELECT session_id, message_rowid_lo, message_rowid_hi FROM sessions",
            [],
            |row| Ok(row.try_into().ok()),
        )?;
        Ok(ranges.map_or(Self::StoredPerRow, |ranges| {
            Self::RowidRanges(RangeOwners::from_ranges(ranges))
        }))
    }

    pub(super) fn matches(&self, conn: &Connection, query: &str) -> TextHits {
        let mut hits = TextHits::default();
        if let Err(error) = self.read_matches(conn, query, &mut hits) {
            hits.record_error(error);
        }
        hits
    }

    fn read_matches(
        &self,
        conn: &Connection,
        query: &str,
        hits: &mut TextHits,
    ) -> rusqlite::Result<()> {
        let (sql, mut lookup) = match self {
            Self::StoredPerRow => (
                "SELECT rowid, rank, session_id FROM messages WHERE messages MATCH ?1",
                None,
            ),
            Self::RowidRanges(owners) => (
                "SELECT rowid, rank FROM messages WHERE messages MATCH ?1",
                Some((
                    owners,
                    conn.prepare("SELECT session_id FROM messages WHERE rowid = ?1")?,
                )),
            ),
        };
        let mut stmt = conn.prepare(sql)?;
        let mut rows = stmt.query([query])?;
        while let Some(row) = rows.next()? {
            let result = (|| -> rusqlite::Result<()> {
                let rowid = row.get(0)?;
                let rank = row.get(1)?;
                let mut fallback_rows;
                let stored = match &mut lookup {
                    None => row.get_ref(2)?.as_str_or_null(),
                    Some((owners, _)) if let Some(id) = owners.sole_owner(rowid) => Ok(Some(id)),
                    Some((_, lookup)) => {
                        fallback_rows = lookup.query([rowid])?;
                        match fallback_rows.next()? {
                            Some(row) => row.get_ref(0)?.as_str_or_null(),
                            None => Ok(None),
                        }
                    }
                };
                match stored {
                    Ok(Some(id)) => hits.record(id, rowid, rank),
                    Ok(None) => hits.has_null_id = true,
                    Err(_) => hits.not_text_ids += 1,
                }
                Ok(())
            })();
            if let Err(error) = result {
                hits.record_error(error);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
