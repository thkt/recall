use crate::{ansi, error::RecallError};
use anyhow::Result;
use itertools::Itertools;
use rusqlite::{Connection, OptionalExtension};
use sha2::{Digest, Sha256};
use std::ops::RangeInclusive;

#[derive(Clone, Copy)]
pub(crate) enum Anchor {
    Message(i64),
    Chunk(i64),
}

pub(crate) fn reference(
    conn: &Connection,
    session: &str,
    anchor: Anchor,
) -> Result<Option<(i64, String)>> {
    let (sql, key) = match anchor {
        Anchor::Chunk(id) => (
            "SELECT id, src_rowid_lo, src_rowid_hi FROM qa_chunks
             WHERE id = ?2 AND session_id = ?1 AND src_rowid_lo IS NOT NULL AND src_rowid_hi IS NOT NULL",
            id,
        ),
        Anchor::Message(row) => (
            "SELECT min(id), min(src_rowid_lo), min(src_rowid_hi) FROM qa_chunks
             WHERE session_id = ?1 AND ?2 BETWEEN src_rowid_lo AND src_rowid_hi
             HAVING min(src_rowid_lo) = max(src_rowid_lo) AND min(src_rowid_hi) = max(src_rowid_hi)",
            row,
        ),
    };
    let range: Option<(i64, i64, i64)> = conn
        .prepare_cached(sql)?
        .query_row((session, key), |r| r.try_into())
        .optional()?;
    let Some((id, lo, hi)) = range else {
        return Ok(None);
    };
    Ok(digest(conn, session, &(lo..=hi))?.map(|hash| (id, hash)))
}

pub(crate) fn verified_bounds(
    conn: &Connection,
    session_id: &str,
    chunk_id: i64,
    expected: &str,
) -> Result<RangeInclusive<i64>> {
    let (chunk_session, lo, hi): (String, Option<i64>, Option<i64>) = conn
        .query_row(
            "SELECT session_id, src_rowid_lo, src_rowid_hi FROM qa_chunks WHERE id = ?1",
            [chunk_id],
            |row| row.try_into(),
        )
        .optional()?
        .ok_or_else(|| RecallError::Usage(format!("No chunk found with id {chunk_id}")))?;

    if chunk_session != session_id {
        return Err(RecallError::Usage(format!(
            "chunk {chunk_id} belongs to session '{}', not '{}'",
            ansi::strip_control_chars(&chunk_session),
            ansi::strip_control_chars(session_id)
        ))
        .into());
    }

    let changed =
        || RecallError::Usage("The indexed conversation changed. Run recall search again.".into());
    let bounds = lo.zip(hi).map(|(lo, hi)| lo..=hi).ok_or_else(changed)?;
    if digest(conn, session_id, &bounds)?.as_deref() != Some(expected) {
        return Err(changed().into());
    }
    Ok(bounds)
}

fn digest(
    conn: &Connection,
    session: &str,
    bounds: &RangeInclusive<i64>,
) -> Result<Option<String>> {
    let mut stmt = conn.prepare_cached(
        "SELECT role, text FROM messages WHERE session_id = ?1 AND rowid BETWEEN ?2 AND ?3 ORDER BY rowid"
    )?;
    let mut rows = stmt.query((session, bounds.start(), bounds.end()))?;
    let mut hash = Sha256::new();
    hash.update((session.len() as u64).to_be_bytes());
    hash.update(session);
    let mut found = false;
    while let Some(row) = rows.next()? {
        found = true;
        for i in [0, 1] {
            let Ok(value) = row.get_ref(i)?.as_str() else {
                return Ok(None);
            };
            hash.update((value.len() as u64).to_be_bytes());
            hash.update(value);
        }
    }
    Ok(found.then(|| format!("{:02x}", hash.finalize().iter().format(""))))
}
