use crate::classify::{SessionType, reclassify_sessions};
use crate::commands::{ReadIndex, open_or_create_db, resolve_db_path};
use crate::envelope::CommandOutput;
use crate::{ansi, db};
use anyhow::Result;
use std::path::PathBuf;

pub(crate) fn run_classify(
    all: bool,
    dry_run: bool,
    db_path: &Option<PathBuf>,
) -> Result<CommandOutput> {
    let path = resolve_db_path(db_path)?;
    let outcomes = if dry_run {
        if path.try_exists()? {
            let mut index = ReadIndex::open(&path)?;
            index.snapshot.refuse()?;
            db::require_supported_schema(&index.conn)?;
            reclassify_sessions(&mut index.conn, all, true)?
        } else {
            Vec::new()
        }
    } else {
        let mut conn = open_or_create_db(&path)?;
        reclassify_sessions(&mut conn, all, false)?
    };
    let automated = outcomes
        .iter()
        .filter(|o| o.session_type == SessionType::Automated)
        .count();
    let interactive = outcomes.len() - automated;

    let mut markdown = String::new();
    if dry_run {
        for o in &outcomes {
            markdown.push_str(&format!(
                "{} [{}] {}\n",
                ansi::strip_control_chars(&o.session_id),
                o.session_type.as_str(),
                o.excerpt
            ));
        }
        markdown.push_str(&format!(
            "dry-run: {} session(s) would be classified ({automated} automated, {interactive} interactive)",
            outcomes.len()
        ));
    } else {
        markdown.push_str(&format!(
            "classified {} session(s): {automated} automated, {interactive} interactive",
            outcomes.len()
        ));
    }
    let data = serde_json::json!({
        "classified": outcomes.len(),
        "automated": automated,
        "interactive": interactive,
        "dry_run": dry_run,
    });
    Ok(CommandOutput::ok(markdown, data))
}

#[cfg(test)]
mod tests;
