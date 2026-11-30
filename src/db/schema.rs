use super::{FTS_TOKENIZER, table_def};
use crate::error::RecallError;
use anyhow::Result;
use rusqlite::Connection;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaState {
    Empty,
    Current,
    Refused(Refusal),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    Incomplete,
    Unsupported,
}

impl Refusal {
    pub(crate) fn guidance(self) -> (&'static str, &'static str) {
        match self {
            Self::Incomplete => (
                "this index was not fully created",
                "run `recall index` to finish it",
            ),
            Self::Unsupported => (
                "this index's schema predates recall 0.14.0 and cannot be opened",
                "build a new index with `recall index` at another `--db-path`, or upgrade this one by running `recall classify` from recall 0.16.1 on it",
            ),
        }
    }

    pub(crate) fn error(self) -> RecallError {
        let (detail, remedy) = self.guidance();
        RecallError::DataError(format!("{detail}; {remedy}"))
    }
}

pub fn schema_state(conn: &Connection) -> Result<SchemaState> {
    let sessions = table_def(conn, "sessions")?;
    let messages = table_def(conn, "messages")?;
    let chunks = table_def(conn, "qa_chunks")?;
    let vectors = table_def(conn, "vec_chunks")?;
    let lacks = |definition: &Option<String>, markers: &[&str]| {
        definition
            .as_ref()
            .is_some_and(|sql| markers.iter().any(|marker| !sql.contains(marker)))
    };
    if lacks(
        &sessions,
        &[
            "session_type",
            "files_scanned",
            "file_size",
            "chunks_indexed",
        ],
    ) || lacks(&messages, &[FTS_TOKENIZER])
        || lacks(&chunks, &["src_rowid_lo", "generation"])
        || lacks(&vectors, &["sub_idx"])
        || chunks
            .as_ref()
            .is_some_and(|sql| sql.contains("chunk_hash"))
    {
        return Ok(SchemaState::Refused(Refusal::Unsupported));
    }
    if sessions.is_none() {
        return Ok(SchemaState::Empty);
    }
    let complete = messages.is_some()
        && chunks.is_some()
        && vectors.is_some()
        && table_def(conn, "messages_vocab")?.is_some()
        && table_def(conn, "parse_diagnostics")?.is_some()
        && table_def(conn, "qa_chunk_generation")?.is_some();
    Ok(if complete {
        SchemaState::Current
    } else {
        SchemaState::Refused(Refusal::Incomplete)
    })
}

pub(crate) fn require_supported_schema(conn: &Connection) -> Result<()> {
    if let SchemaState::Refused(reason @ Refusal::Unsupported) = schema_state(conn)? {
        return Err(reason.error().into());
    }
    Ok(())
}
