use serde_json::json;

use crate::commands::open_or_create_db;
use crate::db;
use crate::test_support::{bare_empty_db, command_index, printed_envelope};

use super::*;

fn assert_usage_error(error: &anyhow::Error, expected: &str) {
    assert!(
        matches!(error.downcast_ref(), Some(RecallError::Usage(message)) if message == expected),
        "{error:#}"
    );
}

#[test]
fn an_unknown_stored_source_is_shown_as_claude() {
    let (_dir, path) = command_index(|conn| {
        db::seed_session(conn, "xyz");
        conn.execute("UPDATE sessions SET source='bogus'", [])
            .unwrap();
    });
    let out = run_show("xyz", false, None, 0, &Some(path)).unwrap();
    assert!(out.markdown.contains("- source: claude\n"));
    assert_eq!(out.data["source"], "claude");
    assert_eq!(out.data["messages"], serde_json::json!([]));
}

// Expected output for a session inserted by db::seed_session.
fn assert_window(
    out: &CommandOutput,
    session: &str,
    chunk: i64,
    window: i64,
    file_line: &str,
    rows: &[(i64, &str, &str, bool)],
) {
    let mut markdown = format!(
        "# slug\n- session_id: {session}\n- date: 1970-01-01\n- project: /p\n- source: claude\n- chunk: {chunk}\n- window: {window}\n{file_line}\n"
    );
    let mut messages = Vec::new();
    for &(rowid, role, text, in_chunk) in rows {
        let marker = if in_chunk { " (chunk)" } else { "" };
        writeln!(markdown, "## [{role}]{marker}\n{text}\n").unwrap();
        messages.push(
            serde_json::json!({ "rowid": rowid, "role": role, "text": text, "in_chunk": in_chunk }),
        );
    }
    assert_eq!(out.markdown, markdown);
    assert_eq!(
        printed_envelope(out),
        serde_json::json!({
            "data": {
                "chunk": chunk, "window": window, "messages": messages,
                "project": "/p", "session_id": session, "slug": "slug", "source": "claude", "timestamp": 0,
            },
            "degraded": false, "notes": [],
        })
    );
}

#[test]
fn windowed_show_prints_only_same_session_messages_within_the_window() {
    let (_dir, db_path) = command_index(|conn| {
        db::seed_session(conn, "sessA");
        db::seed_session(conn, "sessB");
        conn.execute_batch(
            "INSERT INTO messages (rowid, session_id, role, text) VALUES
             (1, 'sessA', 'user', 'AMSG0'), (2, 'sessB', 'user', 'BMSG0'),
             (3, 'sessA', 'user', 'AMSG1'), (4, 'sessB', 'user', 'BMSG1'),
             (5, 'sessA', 'user', 'AMSG2'), (6, 'sessB', 'user', 'BMSG2'),
             (7, 'sessA', 'user', 'AMSG3_BODY'), (8, 'sessB', 'user', 'BMSG3'),
             (9, 'sessA', 'user', 'AMSG4'), (10, 'sessB', 'user', 'BMSG4'),
             (11, 'sessA', 'user', 'AMSG5'), (12, 'sessB', 'user', 'BMSG5'),
             (13, 'sessA', 'user', 'AMSG6'), (14, 'sessB', 'user', 'BMSG6');
         INSERT INTO qa_chunks (id, session_id, content, timestamp, src_rowid_lo, src_rowid_hi)
             VALUES (100, 'sessA', 'AMSG3_BODY', 0, 7, 7);",
        )
        .unwrap();
    });

    let out = run_show("sessA", false, Some(100), 2, &Some(db_path)).unwrap();

    assert_window(
        &out,
        "sessA",
        100,
        2,
        "",
        &[
            (3, "user", "AMSG1", false),
            (5, "user", "AMSG2", false),
            (7, "user", "AMSG3_BODY", true),
            (9, "user", "AMSG4", false),
            (11, "user", "AMSG5", false),
        ],
    );
}

#[test]
fn windowed_show_cuts_a_message_at_4000_characters_and_marks_the_cut() {
    let three_bytes_in_utf8 = "界";
    let (_dir, db_path) = command_index(|conn| {
        db::seed_session(conn, "w1");
        conn.execute(
            "INSERT INTO messages (rowid, session_id, role, text) VALUES
             (1, 'w1', 'user', ?1),
             (2, 'w1', 'user', ?2)",
            [
                format!("{}{}", "a".repeat(3990), three_bytes_in_utf8.repeat(10)),
                format!(
                    "{}\x1b[31m{}",
                    "a".repeat(3990),
                    three_bytes_in_utf8.repeat(11)
                ),
            ],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO qa_chunks (id, session_id, content, timestamp, src_rowid_lo, src_rowid_hi)
             VALUES (60, 'w1', 'body', 0, 2, 2)",
            [],
        )
        .unwrap();
    });

    let out = run_show("w1", false, Some(60), 1, &Some(db_path)).unwrap();

    assert_window(
        &out,
        "w1",
        60,
        1,
        "",
        &[
            (
                1,
                "user",
                &format!("{}{}", "a".repeat(3990), three_bytes_in_utf8.repeat(10)),
                false,
            ),
            (
                2,
                "user",
                &format!("{}{}…", "a".repeat(3990), three_bytes_in_utf8.repeat(10)),
                true,
            ),
        ],
    );
}

#[test]
fn windowed_show_renders_metadata_only_when_range_matches_no_message() {
    let (_dir, db_path) = command_index(|conn| {
        db::seed_session(conn, "w1");
        conn.execute_batch(
            "INSERT INTO messages (rowid, session_id, role, text) VALUES
             (1, 'w1', 'user', 'M0'),
             (2, 'w1', 'user', 'M1');
         INSERT INTO qa_chunks (id, session_id, content, timestamp, src_rowid_lo, src_rowid_hi)
             VALUES (70, 'w1', 'orphan-range', 0, 100000, 100001);",
        )
        .unwrap();
    });

    let out = run_show("w1", false, Some(70), 2, &Some(db_path)).unwrap();

    assert_window(&out, "w1", 70, 2, "", &[]);
}

#[test]
fn verbose_windowed_show_prints_the_file_and_flags_the_chunk_messages() {
    let (_dir, db_path) = command_index(|conn| {
        db::seed_session(conn, "s1");
        conn.execute_batch(
            "INSERT INTO messages (rowid, session_id, role, text) VALUES
             (1, 's1', 'user', 'm0'),
             (2, 's1', 'assistant', 'm1'),
             (3, 's1', 'user', 'm2'),
             (4, 's1', 'assistant', 'm3'),
             (5, 's1', 'user', 'm4');
         INSERT INTO qa_chunks (id, session_id, content, timestamp, src_rowid_lo, src_rowid_hi)
             VALUES (1, 's1', 'm1 m2', 0, 2, 3);",
        )
        .unwrap();
    });

    let out = run_show("s1", true, Some(1), 1, &Some(db_path)).unwrap();

    assert_window(
        &out,
        "s1",
        1,
        1,
        "- file: /f\n",
        &[
            (1, "user", "m0", false),
            (2, "assistant", "m1", true),
            (3, "user", "m2", true),
            (4, "assistant", "m3", false),
        ],
    );
}

#[test]
fn show_on_a_database_file_without_tables_is_a_usage_error_asking_to_run_index() {
    let db_dir = tempfile::TempDir::new().unwrap();
    let db_path = bare_empty_db(db_dir.path());

    let err = run_show("deadbeef", false, None, DEFAULT_WINDOW, &Some(db_path)).unwrap_err();

    assert_usage_error(&err, "Database not found. Run `recall index` first.");
}

fn index_with_control_characters() -> (tempfile::TempDir, PathBuf) {
    command_index(|conn| {
        conn.execute_batch(
            "INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime)
                 VALUES ('abc' || char(7) || '-123', 'claude', '/logs/' || char(27) || '[2Jf.jsonl',
                         '/work/' || char(27) || ']0;PROJ' || char(7) || 'app',
                         'fix-' || char(27) || '[1mlogin' || char(27) || '[0m', 1709251200000, 0.0);
             INSERT INTO messages (rowid, session_id, role, text) VALUES
                 (1, 'abc' || char(7) || '-123', 'user', 'run ' || char(27) || '[31mmake' || char(27) || '[0m'),
                 (2, 'abc' || char(7) || '-123', 'assistant', 'done' || char(7));
             INSERT INTO qa_chunks (id, session_id, content, timestamp, src_rowid_lo, src_rowid_hi) VALUES
                 (1, 'abc' || char(7) || '-123', 'run make done', 1709251200000, 1, 2),
                 (2, 'abc' || char(7) || '-123', 'legacy ' || char(27) || '[31mbody' || char(27) || '[0m', 1709251200000, NULL, NULL);",
        )
        .unwrap();
    })
}

#[test]
fn full_window_and_legacy_outputs_keep_their_fields_and_strip_controls() {
    let (_dir, path) = index_with_control_characters();
    let path = Some(path);
    let header = "# fix-login\n- session_id: abc-123\n- date: 2024-03-01\n- project: /work/app\n- source: claude\n";
    let hint = "This chunk predates message-range tracking; run `recall show abc-123` for the full conversation.";
    for (chunk, extra, body, fields) in [
        (
            None,
            "",
            "## [user]\nrun make\n\n## [assistant]\ndone\n\n".to_owned(),
            json!({"messages": [
                {"role": "user", "text": "run make"},
                {"role": "assistant", "text": "done"}
            ]}),
        ),
        (
            Some(1),
            "- chunk: 1\n- window: 3\n",
            "## [user] (chunk)\nrun make\n\n## [assistant] (chunk)\ndone\n\n".to_owned(),
            json!({"chunk": 1, "window": 3, "messages": [
                {"role": "user", "text": "run make", "rowid": 1, "in_chunk": true},
                {"role": "assistant", "text": "done", "rowid": 2, "in_chunk": true}
            ]}),
        ),
        (
            Some(2),
            "- chunk: 2\n",
            format!("legacy body\n\n{hint}\n"),
            json!({"chunk": 2, "content": "legacy body", "windowed": false, "next_step": hint}),
        ),
    ] {
        let mut expected = json!({"session_id":"abc-123","slug":"fix-login","source":"claude",
            "project":"/work/app","timestamp":1709251200000_i64});
        expected
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        for (id, verbose, file) in [
            ("abc", false, ""),
            ("abc\x07-123", true, "- file: /logs/f.jsonl\n"),
        ] {
            let out = run_show(id, verbose, chunk, 3, &path).unwrap();
            assert_eq!(out.markdown, format!("{header}{extra}{file}\n{body}"));
            assert_eq!(
                printed_envelope(&out),
                json!({"data":expected,"degraded":false,"notes":[]})
            );
        }
    }
}

#[test]
fn a_partial_saved_range_uses_the_legacy_body_and_the_radius_is_bounded() {
    let (_dir, path) = index_with_control_characters();
    let conn = open_or_create_db(&path).unwrap();
    for (requested, expected) in [(-1, 0), (51, 50)] {
        let (_, content) = read::load(&conn, "abc", Some(1), requested).unwrap();
        let Content::Messages {
            window: Some(w), ..
        } = content
        else {
            panic!("expected a message window")
        };
        assert_eq!(w.radius, expected);
    }
    for (lo, hi) in [(Some(1), None), (None, Some(2))] {
        conn.execute(
            "UPDATE qa_chunks SET src_rowid_lo=?1, src_rowid_hi=?2 WHERE id=2",
            [lo, hi],
        )
        .unwrap();
        let (_, content) = read::load(&conn, "abc", Some(2), 3).unwrap();
        assert!(matches!(content, Content::Legacy { chunk: 2, .. }));
    }
}

#[test]
fn missing_session_or_chunk_reports_which_id_failed() {
    let (_dir, path) = index_with_control_characters();
    let path = Some(path);
    for (id, chunk, expected) in [
        ("zzz", None, "No session found matching 'zzz'"),
        ("abc", Some(999), "No chunk found with id 999"),
    ] {
        assert_usage_error(&run_show(id, false, chunk, 0, &path).unwrap_err(), expected);
    }
}

#[test]
fn show_of_a_prefix_shared_by_two_sessions_strips_control_characters_from_the_listed_candidates() {
    let (_dir, db_path) = index_with_control_characters();
    open_or_create_db(&db_path)
        .unwrap()
        .execute(
            "INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime)
                 VALUES ('abc' || char(7) || '-456', 'claude', '/f', '/p',
                         char(27) || ']0;TITLE' || char(7) || 'other', 0, 0.0)",
            [],
        )
        .unwrap();

    let err = run_show("abc", false, None, DEFAULT_WINDOW, &Some(db_path)).unwrap_err();

    assert_usage_error(
        &err,
        "Multiple sessions match 'abc':\n  abc-123  fix-login\n  abc-456  other\nNarrow the session ID prefix to match exactly one session",
    );
}

#[test]
fn windowed_show_of_another_sessions_chunk_strips_control_characters_from_the_owner_id() {
    let (_dir, db_path) = index_with_control_characters();
    db::seed_session(&open_or_create_db(&db_path).unwrap(), "w1");

    let err = run_show("w1", false, Some(1), 2, &Some(db_path)).unwrap_err();

    assert_usage_error(&err, "chunk 1 belongs to session 'abc-123', not 'w1'");
}

#[test]
fn unreadable_saved_messages_keep_the_full_and_windowed_column_diagnostics() {
    let (_dir, conn) = db::setup_test_db();
    db::seed_session(&conn, "s1");
    conn.execute_batch("INSERT INTO messages (rowid, session_id, role, text) VALUES (1, 's1', 'user', 'q');
        INSERT INTO qa_chunks (id, session_id, content, src_rowid_lo, src_rowid_hi) VALUES (1, 's1', 'q', 1, 1);").unwrap();
    for (column, position) in [("role", 0), ("text", 1)] {
        conn.execute_batch(&format!("UPDATE messages SET {column} = NULL"))
            .unwrap();
        for (chunk, index) in [(None, position), (Some(1), position + 1)] {
            let error = read::load(&conn, "s1", chunk, 0)
                .err()
                .expect("invalid column");
            assert_eq!(
                error.to_string(),
                format!("Invalid column type Null at index: {index}, name: {column}")
            );
        }
        conn.execute_batch(&format!("UPDATE messages SET {column} = 'value'"))
            .unwrap();
    }
}
