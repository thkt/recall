use crate::classify::{reclassify_sessions, session_label};
use crate::commands::{ReadIndex, open_or_create_db};
use crate::db;
use crate::envelope::CommandOutput;
use crate::error::RecallError;
use anyhow::Result;
use std::path::Path;

pub(crate) fn run_classify(all: bool, dry_run: bool, path: &Path) -> Result<CommandOutput> {
    let (outcomes, warnings) = if dry_run && !path.try_exists()? {
        (Vec::new(), Vec::new())
    } else {
        let mut conn = if dry_run {
            let index = ReadIndex::open(path)?;
            if let Some(note) = index.stale_note {
                return Err(RecallError::DataError(note).into());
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
    let mut data = serde_json::json!({
        "classified": classified,
        "automated": automated,
        "interactive": interactive,
        "dry_run": dry_run,
    });
    if dry_run {
        data["sessions"] = outcomes.into_iter().map(|o| serde_json::json!({
            "session_id": o.session_id, "label": session_label(o.automated), "excerpt": o.excerpt
        })).collect();
    }
    Ok(CommandOutput::with_warnings(data, warnings))
}
