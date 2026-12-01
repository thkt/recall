use std::collections::{BTreeSet, HashMap};

use anyhow::Result;
use rusqlite::Connection;
use rusqlite::types::ValueRef;

use crate::db::table_def;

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
    pub(super) fn session_ids(&self) -> Vec<Option<&str>> {
        self.sessions
            .keys()
            .map(|id| Some(id.as_str()))
            .chain(self.has_null_id.then_some(None))
            .collect()
    }

    fn record(&mut self, id: &str, rowid: i64, rank: f64) {
        if let Some(hit) = self.sessions.get_mut(id) {
            hit.first_row = hit.first_row.min(rowid);
            if rank
                .total_cmp(&hit.rank)
                .then(rowid.cmp(&hit.best_row))
                .is_lt()
            {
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

    fn record_error(&mut self, error: rusqlite::Error) {
        self.errors += 1;
        self.first_error.get_or_insert(error);
    }
}

pub(super) enum MessageSessions {
    StoredPerRow,
    RowidRanges(RangeOwners),
}

pub(super) struct RangeOwners {
    segments: Vec<(i128, Option<usize>)>,
    session_ids: Vec<String>,
}

impl RangeOwners {
    fn from_ranges(ranges: Vec<(String, i64, i64)>) -> Self {
        let mut events: Vec<(i128, bool, usize)> = Vec::new();
        let mut session_ids = Vec::with_capacity(ranges.len());
        for (i, (session_id, lo, hi)) in ranges.into_iter().enumerate() {
            session_ids.push(session_id);
            if lo <= hi {
                events.push((i128::from(lo), true, i));
                events.push((i128::from(hi) + 1, false, i));
            }
        }
        events.sort_unstable_by_key(|&(at, _, _)| at);
        let mut segments = Vec::new();
        let mut open = BTreeSet::new();
        for boundary in events.chunk_by(|a, b| a.0 == b.0) {
            for &(_, opens, i) in boundary {
                if opens {
                    open.insert(i);
                } else {
                    open.remove(&i);
                }
            }
            let owner = if open.len() == 1 {
                open.first().copied()
            } else {
                None
            };
            segments.push((boundary[0].0, owner));
        }
        Self {
            segments,
            session_ids,
        }
    }

    fn sole_owner(&self, rowid: i64) -> Option<&str> {
        let segment = self
            .segments
            .partition_point(|&(start, _)| start <= i128::from(rowid))
            .checked_sub(1)?;
        let owner = self.segments[segment].1?;
        Some(&self.session_ids[owner])
    }
}

impl MessageSessions {
    pub(super) fn load(conn: &Connection) -> Result<Self> {
        if !table_def(conn, "sessions")?.is_some_and(|sql| sql.contains("message_rowid_lo")) {
            return Ok(Self::StoredPerRow);
        }
        let mut stmt =
            conn.prepare("SELECT session_id, message_rowid_lo, message_rowid_hi FROM sessions")?;
        let mut rows = stmt.query([])?;
        let mut ranges = Vec::new();
        while let Some(row) = rows.next()? {
            let (Ok(id), Ok(lo), Ok(hi)) = (
                row.get_ref(0)?.as_str(),
                row.get_ref(1)?.as_i64(),
                row.get_ref(2)?.as_i64(),
            ) else {
                return Ok(Self::StoredPerRow);
            };
            ranges.push((id.to_owned(), lo, hi));
        }
        Ok(Self::RowidRanges(RangeOwners::from_ranges(ranges)))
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
                let stored = if let Some((owners, lookup)) = &mut lookup {
                    if let Some(owner) = owners.sole_owner(rowid) {
                        hits.record(owner, rowid, rank);
                        return Ok(());
                    }
                    fallback_rows = lookup.query([rowid])?;
                    match fallback_rows.next()? {
                        Some(row) => row.get_ref(0)?,
                        None => ValueRef::Null,
                    }
                } else {
                    row.get_ref(2)?
                };
                match stored.as_str_or_null() {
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
