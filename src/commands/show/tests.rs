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

#[test]
fn windowed_show_uses_session_neighbors_and_marks_the_inclusive_chunk_range() {
    let prefix = "a".repeat(3990);
    let exact = format!("{prefix}{}", "界".repeat(10));
    let over = format!("{prefix}\x1b[31m{}", "界".repeat(11));
    let clipped = format!("{exact}…");
    let turns = [
        ("user", "first"),
        ("assistant", "before"),
        ("user", &exact),
        ("assistant", &over),
        ("user", "last match"),
        ("assistant", "after"),
        ("user", "last"),
    ];
    let (_dir, path) = command_index(|conn| {
        db::seed_session(conn, "a");
        db::seed_session(conn, "b");
        for (role, text) in turns {
            conn.execute(
                "INSERT INTO messages (session_id, role, text)
                 VALUES ('a', ?1, ?2), ('b', 'user', 'other session')",
                [role, text],
            )
            .unwrap();
        }
        conn.execute_batch(
            "INSERT INTO qa_chunks (id, session_id, content, src_rowid_lo, src_rowid_hi) VALUES
             (1, 'a', 'multi', 7, 9), (2, 'a', 'single', 7, 7), (3, 'a', 'only in b', 4, 4),
             (4, 'a', 'past end', 100, 101), (5, 'a', 'reversed', 11, 5);",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO qa_chunks (id, session_id, content) VALUES (6, 'a', ?1)",
            [&over],
        )
        .unwrap();
    });
    let path = Some(path);
    let multi = [(5, false), (7, true), (9, true), (11, false)];
    let single = [(3, false), (5, false), (7, true), (9, false), (11, false)];
    for (chunk, window, verbose, rows) in [
        (1, 1, true, multi.as_slice()),
        (2, 2, false, single.as_slice()),
        (3, 2, false, &[]),
        (4, 2, false, &[]),
        (5, 50, false, &[]),
    ] {
        let out = run_show("a", verbose, Some(chunk), window, &path).unwrap();
        let file = if verbose { "- file: /f\n" } else { "" };
        let mut markdown = format!(
            "# slug\n- session_id: a\n- date: 1970-01-01\n- project: /p\n- source: claude\n- chunk: {chunk}\n- window: {window}\n{file}\n"
        );
        let mut messages = Vec::new();
        for &(rowid, in_chunk) in rows {
            let (role, stored) = turns[rowid / 2];
            let text = if rowid == 7 { &clipped } else { stored };
            let marker = if in_chunk { " (chunk)" } else { "" };
            writeln!(markdown, "## [{role}]{marker}\n{text}\n").unwrap();
            messages.push(json!({"rowid":rowid, "role":role, "text":text, "in_chunk":in_chunk}));
        }
        assert_eq!(out.markdown, markdown, "chunk {chunk}");
        assert_eq!(
            printed_envelope(&out),
            json!({
                "data": {"chunk":chunk, "window":window, "messages":messages, "project":"/p",
                         "session_id":"a", "slug":"slug", "source":"claude", "timestamp":0},
                "degraded": false, "notes": [],
            }),
            "chunk {chunk}"
        );
    }
    let legacy = run_show("a", false, Some(6), 0, &path).unwrap();
    assert_eq!(legacy.data["content"], clipped);
    assert!(legacy.markdown.contains(&format!("\n{clipped}\n\n")));
    let full = run_show("a", false, None, DEFAULT_WINDOW, &path).unwrap();
    let full_text = format!("{exact}界");
    assert_eq!(full.data["messages"][3]["text"], full_text);
    assert!(
        full.markdown
            .contains(&format!("## [assistant]\n{full_text}\n"))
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
    let conn = open_or_create_db(&path).unwrap();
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
    for (requested, expected) in [(-1, 0), (51, 50)] {
        let out = run_show("abc", false, Some(1), requested, &path).unwrap();
        assert_eq!(out.data["window"], expected);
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
fn show_reports_missing_ambiguous_and_wrong_owner_in_lookup_order() {
    let (_dir, path) = index_with_control_characters();
    let conn = open_or_create_db(&path).unwrap();
    for id in ["abc-789", "abc\x07-456", "%_\\", "w1"] {
        db::seed_session(&conn, id);
    }
    conn.execute(
        "UPDATE sessions SET slug=char(27)||']0;TITLE'||char(7)||'other' WHERE session_id=?1",
        ["abc\x07-456"],
    )
    .unwrap();
    let path = Some(path);
    assert_eq!(
        run_show("%_\\", false, None, 0, &path).unwrap().data["session_id"],
        "%_\\"
    );
    for (id, chunk, expected) in [
        ("zzz", None, "No session found matching 'zzz'"),
        ("abc-789", Some(999), "No chunk found with id 999"),
        (
            "w1",
            Some(1),
            "chunk 1 belongs to session 'abc-123', not 'w1'",
        ),
        (
            "abc",
            Some(999),
            "Multiple sessions match 'abc':\n  abc-123  fix-login\n  abc-456  other\n  abc-789  slug\nNarrow the session ID prefix to match exactly one session",
        ),
    ] {
        assert_usage_error(&run_show(id, false, chunk, 0, &path).unwrap_err(), expected);
    }
    conn.execute(
        "UPDATE sessions SET project=NULL WHERE session_id='abc-789'",
        [],
    )
    .unwrap();
    let err = run_show("abc", false, None, 0, &path).unwrap_err();
    assert_eq!(
        err.to_string(),
        "Invalid column type Null at index: 3, name: project"
    );
}

#[test]
fn unreadable_saved_messages_keep_the_full_and_windowed_column_diagnostics() {
    let (_dir, conn) = db::setup_test_db();
    db::seed_session(&conn, "s1");
    conn.execute_batch("INSERT INTO messages (rowid, session_id, role, text) VALUES (1, 's1', 'user', 'q'), (2, 's1', 'assistant', 'outside');
        INSERT INTO qa_chunks (id, session_id, content, src_rowid_lo, src_rowid_hi) VALUES (1, 's1', 'q', 1, 1);").unwrap();
    for (bad_row, column, position) in [(2, "role", 0), (2, "text", 1), (0, "text", 1)] {
        conn.execute(
            "UPDATE messages SET rowid=?1 WHERE text='outside'",
            [bad_row],
        )
        .unwrap();
        conn.execute_batch(&format!(
            "UPDATE messages SET {column} = NULL WHERE rowid={bad_row}"
        ))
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
        conn.execute_batch(&format!(
            "UPDATE messages SET {column} = 'outside' WHERE rowid={bad_row}"
        ))
        .unwrap();
    }
}
