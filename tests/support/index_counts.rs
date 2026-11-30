pub fn scan_counts(overrides: &[(&str, u64)]) -> serde_json::Value {
    let mut counts = serde_json::json!({
        "chunks_created_committed": 0, "chunks_matched_committed": 0,
        "chunks_reconciled_created_committed": 0, "chunks_removed_committed": 0,
        "embeddings_reused_committed": 0, "files_deferred": 0, "files_discovered": 0,
        "files_empty": 0, "files_failed": 0, "files_remaining": 0, "files_unchanged": 0,
        "files_updated": 0, "files_updated_committed": 0, "sessions_chunk_pending": 0,
        "sessions_chunk_remaining": 0, "sessions_chunked_committed": 0, "sessions_chunked_empty": 0,
    });
    apply_counts(&mut counts, overrides);
    counts
}

pub fn index_counts(overrides: &[(&str, u64)]) -> serde_json::Value {
    let mut counts = scan_counts(&[]);
    for key in [
        "chunks_failed",
        "chunks_pending_snapshot",
        "chunks_remaining_snapshot",
        "chunks_save_failed",
        "chunks_saved",
        "chunks_stale",
        "chunks_unattempted",
        "inference_batches",
        "inference_chunks",
        "sessions_stored",
    ] {
        counts[key] = 0.into();
    }
    apply_counts(&mut counts, overrides);
    counts
}

fn apply_counts(counts: &mut serde_json::Value, overrides: &[(&str, u64)]) {
    for (name, value) in overrides {
        assert!(
            counts.get(name).is_some()
                || matches!(
                    *name,
                    "pending_body_bytes_peak"
                        | "pending_metadata_bytes"
                        | "pending_page_chunks_peak"
                        | "pending_pages"
                ),
            "no index count is named {name}"
        );
        counts[name] = (*value).into();
    }
}

pub const ONE_SESSION_PARSED_AND_CHUNKED: &[(&str, u64)] = &[
    ("chunks_created_committed", 1),
    ("chunks_pending_snapshot", 1),
    ("chunks_remaining_snapshot", 1),
    ("chunks_unattempted", 1),
    ("files_discovered", 1),
    ("files_updated", 1),
    ("files_updated_committed", 1),
    ("sessions_chunk_pending", 1),
    ("sessions_chunked_committed", 1),
    ("sessions_stored", 1),
];
