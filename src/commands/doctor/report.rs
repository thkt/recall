use crate::envelope::CommandOutput;
use anyhow::Result;
use std::path::Path;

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
    stale_note: Option<String>,
) -> CommandOutput {
    let mut notes = Vec::new();
    let mut checks_json = Vec::with_capacity(checks.len());
    for (name, status) in checks {
        let (detail, remedy) = match status {
            CheckStatus::Pass => (None, None),
            CheckStatus::Info(detail) => (Some(detail), None),
            CheckStatus::Fail(detail, remedy) => {
                notes.push(format!("{name}: {remedy}"));
                (Some(detail), Some(remedy))
            }
        };
        checks_json.push(serde_json::json!({
            "name": name, "ok": remedy.is_none(), "detail": detail, "remedy": remedy,
        }));
    }
    if let Some(Err(e)) = orphan_repair {
        notes.push(format!("fix: orphan_embeddings: repair failed: {e}"));
    }
    notes.extend(stale_note);
    if checks.is_empty() {
        notes.push("no index: run `recall index`".into());
    }
    let mut data = serde_json::json!({
        "healthy": notes.is_empty(),
        "checks": checks_json,
        "repaired": orphan_repair.map(|r| serde_json::json!({"orphan_embeddings": r.as_ref().ok()})),
    });
    if verbose {
        data["db_path"] = path.to_string_lossy().into_owned().into();
    }
    CommandOutput::with_warnings(data, notes)
}
