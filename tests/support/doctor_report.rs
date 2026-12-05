use serde_json::{Value, json};
use std::fmt::Write;

pub fn passing_check(name: &str) -> Value {
    json!({ "name": name, "detail": null, "ok": true, "remedy": null })
}

pub fn model_check(installed: bool) -> Value {
    let mut check = passing_check("model");
    if !installed {
        check["detail"] = "model not installed; search runs FTS-only".into();
    }
    check
}

pub fn check_report(checks: &[Value], notes: &[&str]) -> Value {
    json!({
        "data": {
            "checks": checks, "healthy": notes.is_empty() && !checks.is_empty(),
            "model_recovered": null, "model_recovery_retryable": null, "repaired": null,
        },
        "degraded": !notes.is_empty(), "notes": notes,
    })
}

pub fn healthy_report(installed: bool) -> Value {
    check_report(
        &[
            passing_check("integrity"),
            passing_check("orphan_embeddings"),
            passing_check("orphan_chunks"),
            passing_check("model_identity"),
            model_check(installed),
        ],
        &[],
    )
}

pub fn no_index_report() -> Value {
    check_report(&[], &["no index: run `recall index`"])
}

pub fn report_text(expected: &Value) -> String {
    let data = &expected["data"];
    let checks = data["checks"].as_array().unwrap();
    if checks.is_empty() {
        return String::new();
    }
    let health = if data["healthy"] == true {
        "healthy"
    } else {
        "degraded"
    };
    let mut text = format!("Health: {health}\n");
    if let Some(count) = data["repaired"]["orphan_embeddings"].as_u64() {
        writeln!(text, "Repaired orphan_embeddings: {count} row(s)").unwrap();
    }
    for note in expected["notes"].as_array().unwrap() {
        let note = note.as_str().unwrap();
        if let Some(e) = note.strip_prefix("fix: orphan_embeddings: repair failed: ") {
            writeln!(text, "Repair failed orphan_embeddings: {e}").unwrap();
        } else if let Some(e) = note.strip_prefix("fix: model: recovery failed: ") {
            writeln!(text, "Model recovery failed: {e}").unwrap();
        }
    }
    if data["model_recovered"] == true {
        text.push_str("Recovered model\n");
    }
    for check in checks {
        let name = check["name"].as_str().unwrap();
        let status = if check["ok"] == true { "ok" } else { "FAIL" };
        write!(text, "  {name} [{status}]").unwrap();
        for (field, separator) in [("detail", " "), ("remedy", " -> ")] {
            if let Some(value) = check[field].as_str() {
                write!(text, "{separator}{value}").unwrap();
            }
        }
        text.push('\n');
    }
    text
}
