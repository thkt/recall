use std::collections::{BTreeSet, HashMap};
use std::str;

use anyhow::Result;
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OptionalExtension};

use crate::db::table_def;

enum StoredSessionId {
    Readable(Option<String>),
    NotText,
}

fn stored_session_id(value: ValueRef<'_>) -> StoredSessionId {
    match value {
        ValueRef::Null => StoredSessionId::Readable(None),
        ValueRef::Text(bytes) => match str::from_utf8(bytes) {
            Ok(id) => StoredSessionId::Readable(Some(id.to_owned())),
            Err(_) => StoredSessionId::NotText,
        },
        ValueRef::Integer(_) | ValueRef::Real(_) | ValueRef::Blob(_) => StoredSessionId::NotText,
    }
}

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
    starts: Vec<i128>,
    owners: Vec<Option<usize>>,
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
        let mut starts = Vec::new();
        let mut owners = Vec::new();
        let mut open: BTreeSet<usize> = BTreeSet::new();
        let mut events = events.into_iter().peekable();
        while let Some((at, opens, i)) = events.next() {
            if opens {
                open.insert(i);
            } else {
                open.remove(&i);
            }
            if events.peek().is_some_and(|&(next, _, _)| next == at) {
                continue;
            }
            starts.push(at);
            owners.push(match open.len() {
                1 => open.first().copied(),
                _ => None,
            });
        }
        Self {
            starts,
            owners,
            session_ids,
        }
    }

    fn sole_owner(&self, rowid: i64) -> Option<&str> {
        let segment = self
            .starts
            .partition_point(|&start| start <= i128::from(rowid))
            .checked_sub(1)?;
        let owner = self.owners[segment]?;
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
        let complete: Option<Vec<(String, i64, i64)>> = stmt
            .query_map([], |row| {
                let StoredSessionId::Readable(Some(session_id)) =
                    stored_session_id(row.get_ref(0)?)
                else {
                    return Ok(None);
                };
                let rowid = |i| match row.get_ref(i) {
                    Ok(ValueRef::Integer(n)) => Ok(Some(n)),
                    Ok(_) => Ok(None),
                    Err(e) => Err(e),
                };
                Ok(rowid(1)?
                    .zip(rowid(2)?)
                    .map(|(lo, hi)| (session_id, lo, hi)))
            })?
            .collect::<rusqlite::Result<Option<_>>>()?;
        Ok(match complete {
            Some(ranges) => Self::RowidRanges(RangeOwners::from_ranges(ranges)),
            None => Self::StoredPerRow,
        })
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
                let stored = match &mut lookup {
                    Some((owners, lookup)) => {
                        if let Some(owner) = owners.sole_owner(rowid) {
                            hits.record(owner, rowid, rank);
                            return Ok(());
                        }
                        lookup
                            .query_row([rowid], |r| Ok(stored_session_id(r.get_ref(0)?)))
                            .optional()?
                            .unwrap_or(StoredSessionId::Readable(None))
                    }
                    None => stored_session_id(row.get_ref(2)?),
                };
                match stored {
                    StoredSessionId::Readable(Some(id)) => hits.record(&id, rowid, rank),
                    StoredSessionId::Readable(None) => hits.has_null_id = true,
                    StoredSessionId::NotText => hits.not_text_ids += 1,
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
