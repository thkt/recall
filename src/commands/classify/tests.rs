use crate::db;
use crate::test_support::printed_envelope;

use super::*;

#[test]
fn preview_prints_one_safe_line_per_session_and_limits_the_excerpt_to_80_characters() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recall.db");
    let conn = open_or_create_db(&path).unwrap();
    let id = "h\x07uman";
    db::seed_session(&conn, id);
    let text = format!("  \t質問\n{}\x1b[1mbcd\x1b[0m", "あ".repeat(75));
    conn.execute(
        "INSERT INTO messages (session_id, role, text) VALUES (?1, 'user', ?2)",
        [id, &text],
    )
    .unwrap();
    drop(conn);

    let out = run_classify(false, true, &Some(path)).unwrap();
    assert_eq!(
        out.markdown,
        format!(
            "human [interactive] 質問 {}bc\ndry-run: 1 session(s) would be classified (0 automated, 1 interactive)",
            "あ".repeat(75)
        )
    );
    assert_eq!(
        printed_envelope(&out),
        serde_json::json!({
            "data": {"automated": 0, "classified": 1, "dry_run": true, "interactive": 1},
            "degraded": false, "notes": [],
        })
    );
}
