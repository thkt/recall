use crate::commands::build_markdown;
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
) -> CommandOutput {
    let mut notes = Vec::new();
    let mut checks_json = Vec::with_capacity(checks.len());
    let mut healthy = true;
    let check_lines = build_markdown(|buf| {
        for (name, status) in checks {
            let (detail, remedy) = match status {
                CheckStatus::Pass => (None, None),
                CheckStatus::Info(detail) => (Some(detail), None),
                CheckStatus::Fail(detail, remedy) => (Some(detail), Some(remedy)),
            };
            let ok = remedy.is_none();
            healthy &= ok;
            write!(buf, "  {name} [{}]", if ok { "ok" } else { "FAIL" })?;
            if let Some(detail) = detail {
                write!(buf, " {detail}")?;
            }
            if let Some(remedy) = remedy {
                write!(buf, " -> {remedy}")?;
                notes.push(Note::shown(format!("{name}: {remedy}")));
            }
            writeln!(buf)?;
            checks_json.push(serde_json::json!({
                "name": name, "ok": ok, "detail": detail, "remedy": remedy,
            }));
        }
        Ok(())
    });
    let markdown = build_markdown(|buf| {
        writeln!(
            buf,
            "Health: {}",
            if healthy { "healthy" } else { "degraded" }
        )?;
        match orphan_repair {
            Some(Ok(n)) => writeln!(buf, "Repaired orphan_embeddings: {n} row(s)")?,
            Some(Err(e)) => {
                writeln!(buf, "Repair failed orphan_embeddings: {e}")?;
                notes.push(Note::shown(format!(
                    "fix: orphan_embeddings: repair failed: {e}"
                )));
            }
            None => {}
        }
        match recovery {
            Some(Ok(())) => writeln!(buf, "Recovered model")?,
            Some(Err(e)) => {
                writeln!(buf, "Model recovery failed: {e}")?;
                notes.push(Note::shown(format!("fix: model: recovery failed: {e}")));
            }
            None => {}
        }
        buf.push_str(&check_lines);
        if verbose {
            writeln!(buf, "DB: {}", path.display())?;
        }
        Ok(())
    });
    let data = serde_json::json!({
        "healthy": healthy,
        "checks": checks_json,
        "repaired": orphan_repair.map(|r| serde_json::json!({"orphan_embeddings": r.as_ref().ok()})),
        "model_recovered": recovery.map(Result::is_ok),
        "model_recovery_retryable": recovery.and_then(|r| r.as_ref().err()).map(RecallError::retryable),
    });
    let degraded = !healthy
        || orphan_repair.is_some_and(Result::is_err)
        || recovery.is_some_and(Result::is_err);
    CommandOutput::with_notes(markdown, data, degraded, notes)
}
