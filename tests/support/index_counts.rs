pub const AUTOMATED_EXCLUDED_NOTE: &str = "1 automated session(s) matching this search were excluded by default; use --include-automated to include them";
pub const MISSING_MODEL_STDERR: &str =
    "note: embedding model not installed; run `recall model download` to enable semantic search.\n";
pub const MISSING_MODEL_NOTE: &str = MISSING_MODEL_STDERR.trim_ascii_end();
pub const MODEL_NOT_INSTALLED_NOTE: &str = "semantic search unavailable: embedding model not installed; run `recall model download` to enable semantic search";
pub const INCOMPLETE_RESULTS_NOTE: &str = "results may be incomplete: some matched sessions that could have ranked in these results were excluded because their index rows were unreadable or carry an unrecognized source; for unreadable rows, run `recall index` to rebuild";

use std::{fmt::Display, path::Path};

pub const FILE_OUTCOMES: [&str; 5] = [
    "files_updated",
    "files_unchanged",
    "files_empty",
    "files_failed",
    "files_deferred",
];

pub fn completed_counts(overrides: &[(&str, u64)], include_embedding: bool) -> serde_json::Value {
    let mut counts = serde_json::json!({
        "chunks_created_committed": 0, "chunks_matched_committed": 0,
        "chunks_reconciled_created_committed": 0, "chunks_removed_committed": 0,
        "embeddings_reused_committed": 0, "files_remaining": 0, "sessions_chunk_pending": 0,
        "sessions_chunk_remaining": 0, "sessions_chunked_empty": 0,
    });
    for key in FILE_OUTCOMES {
        counts[key] = 0.into();
    }
    if include_embedding {
        for key in [
            "chunks_failed",
            "chunks_pending_snapshot",
            "chunks_save_failed",
            "chunks_saved",
            "chunks_stale",
            "inference_batches",
            "inference_chunks",
            "sessions_stored",
        ] {
            counts[key] = 0.into();
        }
    }
    for &(name, value) in overrides {
        assert!(
            counts.get(name).is_some()
                || matches!(
                    name,
                    "pending_body_bytes_peak"
                        | "pending_metadata_bytes"
                        | "pending_page_chunks_peak"
                        | "pending_pages"
                ),
            "no index count is named {name}"
        );
        counts[name] = value.into();
    }
    let count = |key: &str| counts[key].as_u64().unwrap();
    let discovered = FILE_OUTCOMES.map(count).into_iter().sum::<u64>();
    if include_embedding {
        let remaining = count("chunks_pending_snapshot") - count("chunks_saved");
        let unattempted = remaining
            - count("chunks_failed")
            - count("chunks_stale")
            - count("chunks_save_failed");
        counts["chunks_remaining_snapshot"] = remaining.into();
        counts["chunks_unattempted"] = unattempted.into();
    }
    counts["files_discovered"] = discovered.into();
    counts["files_updated_committed"] = counts["files_updated"].clone();
    counts["sessions_chunked_committed"] = counts["sessions_chunk_pending"].clone();
    counts
}

pub const ONE_SESSION_PARSED_AND_CHUNKED: &[(&str, u64)] = &[
    ("chunks_created_committed", 1),
    ("chunks_pending_snapshot", 1),
    ("files_updated", 1),
    ("sessions_chunk_pending", 1),
    ("sessions_stored", 1),
];

pub fn status_report(
    [sessions, chunks, embedded]: [i64; 3],
    ready: bool,
) -> (serde_json::Value, String) {
    let data = serde_json::json!({"embedded":embedded,"model_ready":ready,"qa_chunks":chunks,"sessions":sessions});
    let model = if ready {
        "ready"
    } else {
        "not installed (run `recall model download`)"
    };
    let text = format!(
        "Sessions: {sessions}\nQA chunks: {chunks}\nEmbedded: {embedded}/{chunks}\nModel: {model}\n"
    );
    (data, text)
}

pub fn index_report(overrides: &[(&str, u64)], notes: &[&str]) -> serde_json::Value {
    let counts = completed_counts(overrides, true);
    serde_json::json!({
        "data": {
            "embedded": counts["chunks_saved"], "failed_count": counts["chunks_failed"],
            "preserved_embedded": counts["files_deferred"], "observations": {"counts": counts},
            "parse_diagnostics": [], "skipped_roots": [],
        },
        "degraded": !notes.is_empty(), "notes": notes,
    })
}

pub fn remove_stage_timings(envelope: &mut serde_json::Value) {
    let observations = envelope["data"]["observations"].as_object_mut().unwrap();
    let seconds = observations.remove("seconds").expect("index stage timings");
    assert!(seconds["total"].is_number(), "{seconds}");
}

pub fn claude_diagnostic(
    path: &Path,
    [json, utf8, tail]: [i64; 3],
    unreadable: bool,
) -> serde_json::Value {
    serde_json::json!({
        "file_path": path, "source": "claude", "invalid_json_lines": json,
        "invalid_utf8_lines": utf8, "incomplete_tail_lines": tail, "read_error": unreadable
    })
}

pub fn invalid_lines_note(path: impl Display, json: u64, utf8: u64) -> String {
    format!(
        "{path}: skipped {json} invalid JSON line(s) and {utf8} invalid UTF-8 line(s); repair the source file, then rerun `recall index` (use `recall rebuild` if size and mtime are unchanged)"
    )
}

pub fn incomplete_tail_note(path: impl Display) -> String {
    format!(
        "{path}: 1 incomplete final line(s), possibly still being written; wait for the next append, then rerun `recall index`; if the writer has stopped, repair the source file"
    )
}

pub fn read_error_note(path: impl Display) -> String {
    format!(
        "{path}: 1 file could not be read; check file access and UTF-8 path encoding, then rerun `recall index`; existing indexed data was retained"
    )
}
