use std::path::Path;

use anyhow::Result;
use rusqlite::Connection;

use crate::db::{self, SchemaState};
use crate::envelope::Note;
use crate::error::RecallError;

pub(crate) struct ReadIndex {
    pub(crate) conn: Connection,
    pub(crate) stale_note: Option<Note>,
}

impl ReadIndex {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let (conn, tier) = db::open_db_readonly(path)?;
        Ok(Self {
            conn,
            stale_note: tier.stale_wal_note(path).map(Note::new),
        })
    }

    pub(crate) fn is_never_indexed(&self) -> Result<bool> {
        match db::schema_state(&self.conn)? {
            SchemaState::Current => Ok(false),
            SchemaState::Empty => Ok(true),
            SchemaState::Refused(reason) => Err(self.fail(reason.error().into())),
        }
    }
    #[must_use]
    pub(crate) fn fail(&self, error: anyhow::Error) -> anyhow::Error {
        match &self.stale_note {
            Some(note) => RecallError::DataError(format!("{error}; {}", note.text)).into(),
            None => error,
        }
    }
}
