use anyhow::Result;
use rusqlite::Transaction;

const INDEX_RULES_VERSION: i64 = 2;

pub(super) const PARSED_WITH_CHUNKS_PENDING: i64 = -INDEX_RULES_VERSION;

macro_rules! chunks_pending {
    () => {
        "(chunks_indexed IS NULL OR chunks_indexed < 0)"
    };
}
pub(super) use chunks_pending;

pub(super) fn parser_is_current(value: Option<i64>) -> bool {
    matches!(
        value,
        Some(INDEX_RULES_VERSION | PARSED_WITH_CHUNKS_PENDING)
    )
}

pub(super) fn has_current_chunks(tx: &Transaction, session_id: &str) -> Result<bool> {
    Ok(tx
        .prepare_cached(
            "SELECT 1 FROM sessions JOIN qa_chunks ON qa_chunks.session_id = ?1
             WHERE sessions.session_id = ?1 AND sessions.chunks_indexed = ?2",
        )?
        .exists(rusqlite::params![session_id, INDEX_RULES_VERSION])?)
}

pub(super) fn record_chunked(tx: &Transaction, session_id: &str) -> Result<()> {
    tx.prepare_cached(
        "UPDATE sessions SET chunks_indexed = CASE chunks_indexed WHEN ?1 THEN -?1 ELSE 0 END \
         WHERE session_id = ?2",
    )?
    .execute((PARSED_WITH_CHUNKS_PENDING, session_id))?;
    Ok(())
}
