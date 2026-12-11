use crate::db;
use std::fmt::Write;
use std::path::Path;

use anyhow::Result;

use crate::commands::{ReadIndex, identity_mismatch_note, report_missing_index};
use crate::envelope::CommandOutput;
use crate::model;

pub(crate) fn run_status_with(
    verbose: bool,
    path: &Path,
    model_ready: impl FnOnce() -> bool,
) -> Result<CommandOutput> {
    let model_ok = model_ready();
    let counts = |sessions: i64, chunks: i64, embedded: i64| {
        serde_json::json!({
            "sessions": sessions,
            "qa_chunks": chunks,
            "embedded": embedded,
            "model_ready": model_ok,
        })
    };

    if !path.exists() {
        report_missing_index(path);
        return Ok(CommandOutput::ok(String::new(), counts(0, 0, 0)));
    }

    let index = ReadIndex::open(path)?;
    let conn = &index.conn;

    let (sessions, chunks, embedded) = if index.is_never_indexed()? {
        (0, 0, 0)
    } else {
        (
            db::read_scalar::<i64>(conn, "SELECT COUNT(*) FROM sessions", [])?,
            db::read_scalar::<i64>(conn, "SELECT COUNT(*) FROM qa_chunks", [])?,
            db::read_scalar::<i64>(
                conn,
                "SELECT COUNT(*) FROM qa_chunks WHERE embedded = 1",
                [],
            )?,
        )
    };

    let model = if model_ok {
        format_args!("ready")
    } else {
        format_args!("not installed (run `{}`)", model::DOWNLOAD_COMMAND)
    };
    let mut markdown = format!(
        "Sessions: {sessions}\nQA chunks: {chunks}\nEmbedded: {embedded}/{chunks}\nModel: {model}\n"
    );
    if verbose {
        writeln!(markdown, "DB: {}", path.display())?;
    }

    let mismatch = model::check_index(conn, &model::selected().identity()).err();
    Ok(
        CommandOutput::ok(markdown, counts(sessions, chunks, embedded))
            .with_degraded_note(index.stale_note)
            .with_degraded_note(mismatch.as_ref().map(identity_mismatch_note)),
    )
}

#[cfg(test)]
mod tests;
