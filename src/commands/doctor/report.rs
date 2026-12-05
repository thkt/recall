use crate::envelope::{CommandOutput, Note};
use crate::error::RecallError;
use anyhow::Result;
use std::{fmt::Write, path::Path};

pub(super) enum CheckStatus {
    Pass,
    Info(String),
    Fail(String, &'static str),
}

pub(super) type DoctorCheck = (&'static str, CheckStatus);

pub(super) fn render_doctor_report(
    verbose: bool,
    path: &Path,
    checks: &[DoctorCheck],
    orphan_repair: Option<&Result<usize>>,
    recovery: Option<&Result<(), RecallError>>,
    stale_note: Option<Note>,
) -> Result<CommandOutput> {
    let mut notes = Vec::new();
    let mut check_lines = String::new();
    let mut checks_json = Vec::with_capacity(checks.len());
    for (name, status) in checks {
        let (detail, remedy) = match status {
            CheckStatus::Pass => {
                writeln!(check_lines, "  {name} [ok]")?;
                (None, None)
            }
            CheckStatus::Info(detail) => {
                writeln!(check_lines, "  {name} [ok] {detail}")?;
                (Some(detail), None)
            }
            CheckStatus::Fail(detail, remedy) => {
                writeln!(check_lines, "  {name} [FAIL] {detail} -> {remedy}")?;
                notes.push(Note::shown(format!("{name}: {remedy}")));
                (Some(detail), Some(remedy))
            }
        };
        checks_json.push(serde_json::json!({
            "name": name, "ok": remedy.is_none(), "detail": detail, "remedy": remedy,
        }));
    }
    let mut repair_lines = String::new();
    match orphan_repair {
        Some(Ok(n)) => writeln!(repair_lines, "Repaired orphan_embeddings: {n} row(s)")?,
        Some(Err(e)) => {
            writeln!(repair_lines, "Repair failed orphan_embeddings: {e}")?;
            notes.push(Note::shown(format!(
                "fix: orphan_embeddings: repair failed: {e}"
            )));
        }
        None => {}
    }
    match recovery {
        Some(Ok(())) => writeln!(repair_lines, "Recovered model")?,
        Some(Err(e)) => {
            writeln!(repair_lines, "Model recovery failed: {e}")?;
            notes.push(Note::shown(format!("fix: model: recovery failed: {e}")));
        }
        None => {}
    }
    notes.extend(stale_note);
    let healthy = !checks.is_empty() && notes.is_empty();
    let mut buf = String::new();
    if checks.is_empty() {
        notes.push(Note::shown("no index: run `recall index`"));
    } else {
        writeln!(
            buf,
            "Health: {}",
            if healthy { "healthy" } else { "degraded" }
        )?;
        buf.push_str(&repair_lines);
        buf.push_str(&check_lines);
        if verbose {
            writeln!(buf, "DB: {}", path.display())?;
        }
    }
    let data = serde_json::json!({
        "healthy": healthy,
        "checks": checks_json,
        "repaired": orphan_repair.map(|r| serde_json::json!({"orphan_embeddings": r.as_ref().ok()})),
        "model_recovered": recovery.map(Result::is_ok),
        "model_recovery_retryable": recovery.and_then(|r| r.as_ref().err()).map(RecallError::retryable),
    });
    Ok(CommandOutput::with_warnings(buf, data, notes))
}
