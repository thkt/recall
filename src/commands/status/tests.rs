use crate::commands::open_or_create_db;
use crate::test_support::TestSql as _;
use crate::test_support::{bare_empty_db, seed_text_vector, seed_unrecorded_vector};

use super::*;
use crate::test_support::counts::status_report;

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
    let check = |path: &Path, counts, coverage| {
        for ready in [false, true] {
            let out = run_status_with(false, false, path, || ready).unwrap();
            let (data, text) = status_report(counts, ready, coverage);
            out.assert_clean_output(&text, &data);
        }
    };
    check(&empty, [0, 0, 0], "0/0");
    check(&indexed, [2, 3, 1], "1/3 (33%)");
    let tty = run_status_with(false, true, &indexed, || true).unwrap();
    assert!(tty.markdown.contains("1/3 (33%)  ██████░░░░░░░░░░░░░░"));
    for missing in [101, 102, 103] {
        seed_unrecorded_vector(&conn, missing, body);
    }
    check(&indexed, [2, 3, 1], "1/3 (33%)");
    for id in [2, 3] {
        seed_text_vector(&conn, id, body);
    }
    check(&indexed, [2, 3, 3], "3/3 (100%)");

    conn.batch("UPDATE sessions SET source = 'codex' WHERE session_id = 'empty'");
    let mixed = run_status_with(false, false, &indexed, || true).unwrap();
    assert!(
        mixed
            .markdown
            .contains("Sessions: 2  (Claude Code: 1 · Codex: 1)")
    );

    conn.batch("UPDATE sessions SET source = NULL WHERE session_id = 'empty'");
    let mixed = run_status_with(false, false, &indexed, || true).unwrap();
    assert!(
        mixed
            .markdown
            .contains("Claude Code: 1 · Codex: 0 · Other: 1")
    );

    conn.batch("ALTER TABLE qa_chunks RENAME COLUMN embedded TO embedded_old");
    assert!(run_status_with(false, false, &indexed, || true).is_err());
}
