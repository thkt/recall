use crate::commands::open_or_create_db;
use crate::test_support::TestSql as _;
use crate::test_support::{bare_empty_db, seed_unrecorded_vector};

use super::*;
use crate::test_support::counts::status_report;

#[test]
fn status_counts_distinct_embedded_chunks_and_reports_model_availability_independently() {
    let dir = tempfile::tempdir().unwrap();
    let empty = bare_empty_db(dir.path());
    let indexed = dir.path().join("indexed.db");
    let conn = open_or_create_db(&indexed).unwrap();
    let body = "one chunk, two sub-embeddings";
    conn.seed_pending_chunks([body; 3]);
    conn.seed_session("empty");
    for sub in 0..2 {
        seed_unrecorded_vector(&conn, 1, Some(sub), body);
    }
    let check = |path: &Path, counts| {
        for ready in [false, true] {
            let out = run_status_with(false, path, || ready).unwrap();
            let (data, text) = status_report(counts, ready);
            out.assert_clean_output(&text, &data);
        }
    };
    check(&empty, [0, 0, 0]);
    check(&indexed, [2, 3, 1]);
    for missing in [101, 102, 103] {
        seed_unrecorded_vector(&conn, missing, Some(0), body);
    }
    check(&indexed, [2, 3, 4]);
}
