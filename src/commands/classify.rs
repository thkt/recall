use crate::classify::{SessionType, reclassify_sessions};
use crate::commands::{ReadIndex, build_markdown, open_or_create_db, resolve_db_path};
use crate::envelope::CommandOutput;
use crate::{ansi, db};
use anyhow::Result;
use std::fmt::Write;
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
    let classified = outcomes.len();
    let interactive = classified - automated;
    let markdown = if dry_run {
        build_markdown(|out| {
            for o in &outcomes {
                let id = ansi::strip_control_chars(&o.session_id);
                let label = o.session_type.as_str();
                writeln!(out, "{id} [{label}] {}", o.excerpt)?;
            }
            write!(
                out,
                "dry-run: {classified} session(s) would be classified ({automated} automated, {interactive} interactive)"
            )
        })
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

#[cfg(test)]
mod tests;
