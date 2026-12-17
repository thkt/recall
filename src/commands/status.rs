use std::fmt::Write;
use std::path::Path;

use anyhow::Result;

use crate::commands::{ReadIndex, identity_mismatch_note, report_missing_index};
use crate::envelope::CommandOutput;
use crate::model;

pub(crate) fn run_status_with(
    verbose: bool,
    interactive: bool,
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

    let (sessions, claude, codex, chunks, embedded): (i64, i64, i64, i64, i64) =
        if index.is_never_indexed()? {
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

    let model = if model_ok {
        format_args!("ready")
    } else {
        format_args!("not installed (run `{}`)", model::DOWNLOAD_COMMAND)
    };
    let other = sessions - claude - codex;
    let extra = if other > 0 {
        format!(" · Other: {other}")
    } else {
        String::new()
    };
    let mut markdown = format!(
        "Sessions: {sessions}  (Claude Code: {claude} · Codex: {codex}{extra})\nQA chunks: {chunks}\nEmbedded: {embedded}/{chunks}"
    );
    if chunks > 0 {
        let percent = i128::from(embedded) * 100 / i128::from(chunks);
        write!(markdown, " ({percent}%)")?;
        if interactive {
            let filled = usize::try_from(percent / 5)?;
            write!(
                markdown,
                "  {}{}",
                "█".repeat(filled),
                "░".repeat(20 - filled)
            )?;
        }
    }
    writeln!(markdown, "\nModel: {model}")?;
    if sessions > 0 && !model_ok {
        writeln!(markdown, "Keyword search is available without a model.")?;
    }
    if verbose {
        writeln!(markdown, "DB: {}", path.display())?;
    }

    let mismatch = model::check_selected_index(conn).err();
    Ok(
        CommandOutput::ok(markdown, counts(sessions, chunks, embedded))
            .with_degraded_note(index.stale_note)
            .with_degraded_note(mismatch.as_ref().map(identity_mismatch_note)),
    )
}

#[cfg(test)]
mod tests;
