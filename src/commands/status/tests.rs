use crate::commands::open_or_create_db;
use crate::commands::search::run_search_with;
use crate::test_support::{bare_empty_db, printed_envelope, search_command, seed_healthy_index};
use crate::{db, embedder};

use super::*;

#[test]
fn status_counts_a_chunk_with_two_sub_embeddings_as_one_embedded_chunk() {
    let db_dir = tempfile::TempDir::new().unwrap();
    let db_path = db_dir.path().join("recall.db");
    let conn = open_or_create_db(&db_path).unwrap();
    db::seed_session(&conn, "s1");
    db::seed_chunk(&conn, 1, "one chunk, two sub-embeddings");
    let embedding = embedder::MockEmbedder::deterministic_vector("one chunk, two sub-embeddings");
    conn.execute(
        "INSERT INTO vec_chunks (embedding, chunk_id, sub_idx) VALUES (vec_int8(?1), 1, 0), (vec_int8(?1), 1, 1)",
        [embedder::quantize_int8(&embedding)],
    )
    .unwrap();
    drop(conn);

    let out = run_status_with(false, &Some(db_path), || true).unwrap();

    assert_eq!(
        out.markdown,
        "Sessions: 1\nQA chunks: 1\nEmbedded: 1/1\nModel: ready\n"
    );
    assert_eq!(
        printed_envelope(&out),
        serde_json::json!({
            "data": { "embedded": 1, "model_ready": true, "qa_chunks": 1, "sessions": 1 },
            "degraded": false,
            "notes": [],
        })
    );
}

#[test]
fn status_without_a_database_reports_zero_counts_and_does_not_create_it() {
    let db_dir = tempfile::TempDir::new().unwrap();
    let db_path = db_dir.path().join("missing.db");

    let out = run_status_with(false, &Some(db_path.clone()), || true).unwrap();

    assert_eq!(out.markdown, "");
    assert_eq!(
        printed_envelope(&out),
        serde_json::json!({
            "data": { "embedded": 0, "model_ready": true, "qa_chunks": 0, "sessions": 0 },
            "degraded": false,
            "notes": [],
        })
    );
    assert!(
        !db_path.exists(),
        "status must not create the database while reporting"
    );
}

#[test]
fn status_of_a_table_less_file_reports_zero_counts_and_a_missing_model_without_degrading() {
    let db_dir = tempfile::TempDir::new().unwrap();
    let db_path = bare_empty_db(db_dir.path());

    let out = run_status_with(false, &Some(db_path), || false).unwrap();

    assert_eq!(
        out.markdown,
        "Sessions: 0\nQA chunks: 0\nEmbedded: 0/0\nModel: not installed (run `recall model download`)\n"
    );
    assert_eq!(
        printed_envelope(&out),
        serde_json::json!({
            "data": { "embedded": 0, "model_ready": false, "qa_chunks": 0, "sessions": 0 },
            "degraded": false,
            "notes": [],
        })
    );
}

#[test]
fn status_and_search_report_why_index_identity_prevents_model_loading() {
    let db_dir = tempfile::tempdir().unwrap();
    let db_path = db_dir.path().join("recall.db");
    let conn = open_or_create_db(&db_path).unwrap();
    let path = Some(db_path);
    seed_healthy_index(&conn);
    conn.execute(
        "INSERT INTO messages (session_id, role, text) VALUES ('s1', 'user', 'healthy')",
        [],
    )
    .unwrap();

    for (change, reason) in [
        (
            "UPDATE embedding_identity SET fingerprint = 'other-model'",
            "index embedding identity mismatch; use a separate --db-path for this model or select the matching --model-manifest",
        ),
        (
            "ALTER TABLE embedding_identity RENAME COLUMN fingerprint TO broken",
            "no such column: fingerprint in SELECT fingerprint FROM embedding_identity WHERE singleton=1 at offset 7",
        ),
    ] {
        conn.execute_batch(change).unwrap();
        let status = run_status_with(false, &path, || true).unwrap();
        let search = run_search_with(search_command("healthy"), &path, || {
            panic!("identity check failed but the model loader ran")
        })
        .unwrap();
        assert_eq!(search.data["results"][0]["session_id"], "s1");
        let note = format!("semantic search unavailable: {reason}; results are text-only");
        for out in [status, search] {
            let json = printed_envelope(&out);
            assert_eq!(json["degraded"], true);
            assert_eq!(json["notes"], serde_json::json!([note]));
            assert_eq!(
                crate::output::render_text_notes(&out),
                format!("note: {note}\n")
            );
        }
    }
}
