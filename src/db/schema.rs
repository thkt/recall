use super::{FTS_TOKENIZER, table_def};
use crate::error::RecallError;
use anyhow::Result;
use rusqlite::Connection;

pub(crate) const REINDEX_SEPARATELY: &str = "keep this database and run `recall index --db-path <new-path>` with the available logs. Verify the new index before switching";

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
            Self::Unsupported => ("this index has an unsupported schema", REINDEX_SEPARATELY),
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
    const SESSION_COLUMNS: &[&str] = &[
        "session_type",
        "file_size",
        "chunks_indexed",
        "message_rowid_lo",
        "message_rowid_hi",
    ];
    let mut state = if table_def(conn, "sessions")?.is_none() {
        SchemaState::Empty
    } else {
        let sessions = conn.prepare("SELECT * FROM sessions LIMIT 0")?;
        if SESSION_COLUMNS
            .iter()
            .all(|name| sessions.column_index(name).is_ok())
        {
            SchemaState::Current
        } else {
            SchemaState::Refused(Refusal::Unsupported)
        }
    };
    for (name, required) in [
        ("messages", &[FTS_TOKENIZER][..]),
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
            None if state == SchemaState::Current => {
                state = SchemaState::Refused(Refusal::Incomplete)
            }
            _ => {}
        }
    }
    for name in ["parse_diagnostics", "qa_chunk_generation"] {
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
