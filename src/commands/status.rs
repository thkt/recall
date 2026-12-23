use std::path::Path;

use anyhow::Result;

use crate::commands::{ReadIndex, identity_mismatch_note};
use crate::envelope::CommandOutput;
use crate::model;

pub(crate) fn run_status_with(
    verbose: bool,
    path: &Path,
    model_ready: impl FnOnce() -> bool,
) -> Result<CommandOutput> {
    let counts = |(sessions, claude, codex, chunks, embedded): (i64, i64, i64, i64, i64)| {
        let ready = model_ready();
        let mut data = serde_json::json!({
            "sessions": sessions,
            "sources": {"claude":claude, "codex":codex, "other":sessions-claude-codex},
            "qa_chunks": chunks,
            "embedded": embedded,
            "embedded_percent": (i128::from(embedded)*100).checked_div(i128::from(chunks)),
            "model_ready": ready,
        });
        if !ready {
            data["model_hint"] = model::DegradedReason::NotInstalled.user_note().into();
        }
        if verbose {
            data["db_path"] = path.to_string_lossy().into_owned().into();
        }
        CommandOutput::ok(data)
    };

    if !path.try_exists()? {
        return Ok(
            counts((0, 0, 0, 0, 0)).with_degraded_note(Some("no index: run `recall index`".into()))
        );
    }
    let index = ReadIndex::open(path)?;
    let conn = &index.conn;

    let totals = if index.is_never_indexed()? {
        (0, 0, 0, 0, 0)
    } else {
        conn.query_row(
            "SELECT * FROM
                (SELECT count(*), count(*) FILTER (WHERE source = 'claude'),
                    count(*) FILTER (WHERE source = 'codex') FROM sessions),
                (SELECT count(*), count(*) FILTER (WHERE embedded = 1) FROM qa_chunks)",
            [],
            |row| row.try_into(),
        )?
    };

    let mismatch = model::check_selected_index(conn).err();
    Ok(counts(totals)
        .with_degraded_note(index.stale_note)
        .with_degraded_note(mismatch.as_ref().map(identity_mismatch_note)))
}

#[cfg(test)]
mod tests;
