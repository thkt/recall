use std::env;
use std::fs::create_dir_all;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rusqlite::Connection;

use crate::db;
use crate::envelope::Note;
use crate::error::RecallError;
use crate::model::{self, DegradedReason, EmbedderLoad};
use crate::runtime::{create_private_file, home_dir, info as cli_info};

pub(crate) mod classify;
pub(crate) mod doctor;
pub(crate) mod index;
mod read_index;
pub(crate) mod search;
pub(crate) mod show;
pub(crate) mod status;

pub(crate) use read_index::ReadIndex;

fn report_missing_index(path: &Path) {
    cli_info(&format!("database not found at {}", path.display()));
    cli_info("run `recall index` to create the index.");
}

pub(crate) fn open_or_create_db(path: &Path) -> Result<Connection> {
    if let Err(error) = create_dir_all(path.parent().unwrap_or(Path::new("")))
        .and_then(|()| create_private_file(path))
        && error.kind() != ErrorKind::AlreadyExists
    {
        return Err(error).context("Failed to create database file");
    }
    {
        let (existing, _) = db::open_db_readonly(path)?;
        db::require_supported_schema(&existing)?;
        model::check_index(&existing, &model::selected().identity())
            .map_err(|e| RecallError::DataError(e.to_string()))?;
    }
    let mut conn = db::open_db(path).context("Failed to open database")?;
    model::bind_index(&mut conn, model::selected())?;
    Ok(conn)
}

pub(crate) fn identity_mismatch_note(error: &model::IndexIdentityError) -> Note {
    Note::new(format!(
        "semantic search unavailable: {error}; results are text-only"
    ))
}

pub(crate) fn resolve_db_path(db_path: &Option<PathBuf>) -> Result<PathBuf> {
    if let Some(path) = db_path {
        return Ok(path.clone());
    }
    let data_home = env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| home_dir().map(|home| home.join(".local/share")))
        .context("Could not determine home directory")?;
    Ok(data_home
        .join("recall/indexes")
        .join(model::selected().identity())
        .join("recall.db"))
}

pub(crate) fn report_model_load(
    loaded: EmbedderLoad,
    report_info: impl FnOnce(&str),
) -> EmbedderLoad {
    loaded.inspect_err(|&reason| {
        report_info(&search_degraded_note(reason));
        reason.log_load_failure();
    })
}

pub(crate) fn search_degraded_note(reason: DegradedReason) -> String {
    format!("note: {}.", reason.user_note())
}

#[cfg(test)]
mod tests;
