use crate::commands::open_or_create_db;

use super::*;
use crate::test_support::{TestSql as _, bare_empty_db, seed_text_vector, seed_unrecorded_vector};

#[test]
fn status_counts_chunks_marked_embedded_and_reports_model_availability_independently() {
    let dir = tempfile::tempdir().unwrap();
    let empty = bare_empty_db(dir.path());
    let indexed = dir.path().join("indexed.db");
    let conn = open_or_create_db(&indexed).unwrap();
    let body = "one chunk";
    conn.seed_pending_chunks([body; 3]);
    conn.seed_session("empty");
    seed_text_vector(&conn, 1, body);
    let check = |path: &Path, [sessions, chunks, embedded]: [i64; 3], percent: Option<i64>| {
        for ready in [false, true] {
            let out = run_status_with(false, path, || ready).unwrap();
            let mut expected = serde_json::json!({
                "sessions": sessions,
                "sources": {"claude":sessions, "codex":0, "other":0},
                "model_ready": ready,
                "qa_chunks": chunks,
                "embedded": embedded,
                "embedded_percent": percent
            });
            if !ready {
                expected["model_hint"] = "embedding model not installed; keyword search is available; run `recall model download` to enable semantic search".into();
            }
            out.assert_clean_output(&expected);
        }
    };
    check(&empty, [0, 0, 0], None);
    check(&indexed, [2, 3, 1], Some(33));
    for missing in [101, 102, 103] {
        seed_unrecorded_vector(&conn, missing, body);
    }
    check(&indexed, [2, 3, 1], Some(33));
    for id in [2, 3] {
        seed_text_vector(&conn, id, body);
    }
    check(&indexed, [2, 3, 3], Some(100));

    conn.batch("UPDATE sessions SET source = 'codex' WHERE session_id = 'empty'");
    let mixed = run_status_with(false, &indexed, || true).unwrap();
    assert_eq!(
        mixed.json()["sources"],
        serde_json::json!({"claude":1,"codex":1,"other":0})
    );

    conn.batch("UPDATE sessions SET source = NULL WHERE session_id = 'empty'");
    let mixed = run_status_with(false, &indexed, || true).unwrap();
    assert_eq!(
        mixed.json()["sources"],
        serde_json::json!({"claude":1,"codex":0,"other":1})
    );

    conn.batch("ALTER TABLE qa_chunks RENAME COLUMN embedded TO embedded_old");
    assert!(run_status_with(false, &indexed, || true).is_err());
}
