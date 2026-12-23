use crate::{ansi, error::RecallError, model::digest_hex};
use anyhow::Result;
use rusqlite::{Connection, OptionalExtension};
use sha2::{Digest, Sha256};
use std::ops::RangeInclusive;

fn bounds(conn: &Connection, session: &str, id: i64) -> Result<Option<RangeInclusive<i64>>> {
    let (owner, lo, hi): (String, Option<i64>, Option<i64>) = conn
        .prepare_cached(
            "SELECT session_id, src_rowid_lo, src_rowid_hi FROM qa_chunks WHERE id = ?1",
        )?
        .query_row([id], |row| row.try_into())
        .optional()?
        .ok_or_else(|| RecallError::Usage(format!("No chunk found with id {id}")))?;
    if owner != session {
        return Err(RecallError::Usage(format!(
            "chunk {id} belongs to session '{}', not '{}'",
            ansi::strip_control_chars(&owner),
            ansi::strip_control_chars(session)
        ))
        .into());
    }
    Ok(lo.zip(hi).map(|(lo, hi)| lo..=hi))
}

pub(crate) fn reference(
    conn: &Connection,
    session: &str,
    id: i64,
) -> Result<Option<(i64, String)>> {
    let Some(range) = bounds(conn, session, id)? else {
        return Ok(None);
    };
    Ok(digest(conn, session, &range, |_, _, _| {})?.map(|hash| (id, hash)))
}

pub(crate) fn read_verified(
    conn: &Connection,
    session_id: &str,
    chunk_id: i64,
    expected: &str,
    visit: impl FnMut(i64, &str, &str),
) -> Result<RangeInclusive<i64>> {
    let changed =
        || RecallError::Usage("The indexed conversation changed. Run recall search again.".into());
    let bounds = bounds(conn, session_id, chunk_id)?.ok_or_else(changed)?;
    if digest(conn, session_id, &bounds, visit)?.as_deref() != Some(expected) {
        return Err(changed().into());
    }
    Ok(bounds)
}

fn digest(
    conn: &Connection,
    session: &str,
    bounds: &RangeInclusive<i64>,
    mut visit: impl FnMut(i64, &str, &str),
) -> Result<Option<String>> {
    let mut stmt = conn.prepare_cached(
        "SELECT id, c1, c2 FROM messages_content WHERE c0 = ?1 AND id BETWEEN ?2 AND ?3 ORDER BY id"
    )?;
    let mut rows = stmt.query((session, bounds.start(), bounds.end()))?;
    let mut hash = Sha256::new();
    hash.update((session.len() as u64).to_be_bytes());
    hash.update(session);
    let mut found = false;
    while let Some(row) = rows.next()? {
        found = true;
        let (Ok(role), Ok(text)) = (row.get_ref(1)?.as_str(), row.get_ref(2)?.as_str()) else {
            return Ok(None);
        };
        visit(row.get(0)?, role, text);
        for value in [role, text] {
            hash.update((value.len() as u64).to_be_bytes());
            hash.update(value);
        }
    }
    Ok(found.then(|| digest_hex(&hash.finalize())))
}
