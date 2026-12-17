pub const MISSING_MODEL_STDERR: &str =
    "note: embedding model not installed; run `recall model download` to enable semantic search.\n";
pub const MISSING_MODEL_NOTE: &str = MISSING_MODEL_STDERR.trim_ascii_end();
pub const MODEL_NOT_INSTALLED_NOTE: &str = "semantic search unavailable: embedding model not installed; run `recall model download` to enable semantic search";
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

pub fn status_report(
    [sessions, chunks, embedded]: [i64; 3],
    ready: bool,
    coverage: &str,
) -> (serde_json::Value, String) {
    let data = serde_json::json!({"embedded":embedded,"model_ready":ready,"qa_chunks":chunks,"sessions":sessions});
    let model = if ready {
        "ready"
    } else {
        "not installed (run `recall model download`)"
    };
    let text = format!(
        "Sessions: {sessions}  (Claude Code: {sessions} · Codex: 0)\nQA chunks: {chunks}\nEmbedded: {coverage}\nModel: {model}\n{}",
        if sessions > 0 && !ready {
            "Keyword search is available without a model.\n"
        } else {
            ""
        }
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
