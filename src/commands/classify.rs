use crate::classify::{reclassify_sessions, session_label};
use crate::commands::{ReadIndex, open_or_create_db};
use crate::envelope::CommandOutput;
use crate::error::RecallError;
use crate::{ansi, db};
use anyhow::Result;
use std::fmt::Write;
use std::path::Path;

pub(crate) fn run_classify(all: bool, dry_run: bool, path: &Path) -> Result<CommandOutput> {
    let outcomes = if dry_run && !path.try_exists()? {
        Vec::new()
    } else {
        let mut conn = if dry_run {
            let index = ReadIndex::open(path)?;
            if let Some(note) = index.stale_note {
                return Err(RecallError::DataError(note.text).into());
            }
            db::require_supported_schema(&index.conn)?;
            index.conn
        } else {
            open_or_create_db(path)?
        };
        reclassify_sessions(&mut conn, all, dry_run)?
    };
    let automated = outcomes.iter().filter(|o| o.automated).count();
    let classified = outcomes.len();
    let interactive = classified - automated;
    let markdown = if dry_run {
        let mut out = String::new();
        for o in &outcomes {
            let id = ansi::strip_control_chars(&o.session_id);
            let label = session_label(o.automated);
            writeln!(out, "{id} [{label}] {}", o.excerpt)?;
        }
        write!(
            out,
            "dry-run: {classified} session(s) would be classified ({automated} automated, {interactive} interactive)"
        )?;
        out
    } else {
        format!(
            "classified {classified} session(s): {automated} automated, {interactive} interactive"
        )
    };
    let data = serde_json::json!({
        "classified": classified,
        "automated": automated,
        "interactive": interactive,
        "dry_run": dry_run,
    });
    Ok(CommandOutput::ok(markdown, data))
}
