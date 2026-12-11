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
    VectorLayout,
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
            Self::VectorLayout => (
                "this index stores its embeddings in an earlier layout",
                "unset `RECALL_DB` and drop `--db-path` to build a new index with `recall index`, or use this index with the recall version that built it",
            ),
        }
    }

    pub(crate) fn error(self) -> RecallError {
        let (detail, remedy) = self.guidance();
        RecallError::DataError(format!("{detail}; {remedy}"))
    }
}

pub fn schema_state(conn: &Connection) -> Result<SchemaState> {
    let mut state = SchemaState::Current;
    const SESSION_MARKERS: &[&str] = &["session_type", "file_size", "chunks_indexed"];
    for (name, required) in [
        ("sessions", SESSION_MARKERS),
        ("messages", &[FTS_TOKENIZER]),
        ("qa_chunks", &["src_rowid_lo", "generation"]),
        ("vec_chunks", &[]),
    ] {
        match table_def(conn, name)? {
            Some(sql)
                if name == "qa_chunks"
                    && (sql.contains("vec_rowid_lo") || !sql.contains("embedded")) =>
            {
                state = SchemaState::Refused(Refusal::VectorLayout);
            }
            Some(sql)
                if required.iter().any(|marker| !sql.contains(marker))
                    || (name == "qa_chunks" && sql.contains("chunk_hash")) =>
            {
                state = SchemaState::Refused(Refusal::Unsupported);
            }
            None if name == "sessions" => state = SchemaState::Empty,
            None if state == SchemaState::Current => {
                state = SchemaState::Refused(Refusal::Incomplete)
            }
            _ => {}
        }
    }
    for name in ["messages_vocab", "parse_diagnostics", "qa_chunk_generation"] {
        if state == SchemaState::Current && table_def(conn, name)?.is_none() {
            return Ok(SchemaState::Refused(Refusal::Incomplete));
        }
    }
    Ok(state)
}

pub(crate) fn require_supported_schema(conn: &Connection) -> Result<()> {
    if let SchemaState::Refused(reason @ (Refusal::Unsupported | Refusal::VectorLayout)) =
        schema_state(conn)?
    {
        return Err(reason.error().into());
    }
    Ok(())
}
