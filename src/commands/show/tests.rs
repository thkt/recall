use crate::test_support::TestSql as _;
use serde_json::json;

use crate::commands::open_or_create_db;
use crate::db;
use crate::test_support::command_index;

use super::*;

#[test]
fn show_resolves_session_prefixes_and_renders_control_characters_in_all_views() {
    let (_dir, path) = command_index(|conn| {
        conn.batch("INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime)
                 VALUES ('abc' || char(7) || '-123', 'claude', '/logs/' || char(27) || '[2Jf.jsonl',
                         '/work/' || char(27) || ']0;PROJ' || char(7) || 'app',
                         'fix-' || char(27) || '[1mlogin' || char(27) || '[0m', 1709251200000, 0.0);
             INSERT INTO messages (rowid, session_id, role, text) VALUES
                 (1, 'abc' || char(7) || '-123', 'user', 'run ' || char(27) || '[31mmake' || char(27) || '[0m'),
                 (2, 'abc' || char(7) || '-123', 'assistant', 'done' || char(7));
             INSERT INTO qa_chunks (id, session_id, content, timestamp, src_rowid_lo, src_rowid_hi) VALUES
                 (1, 'abc' || char(7) || '-123', 'run make done', 1709251200000, 1, 2),
                 (2, 'abc' || char(7) || '-123', 'legacy ' || char(27) || '[31mbody' || char(27) || '[0m', 1709251200000, NULL, NULL);");
    });
    let conn = open_or_create_db(&path).unwrap();
    let header = "# fix-login\n- session_id: abc-123\n- date: 2024-03-01\n- project: /work/app\n- source: claude\n";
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
            "## [user]\nrun make\n\n## [assistant]\ndone\n\n".to_owned(),
            json!({"chunk": 2, "messages": [
                {"role": "user", "text": "run make"},
                {"role": "assistant", "text": "done"}
            ]}),
        ),
    ] {
        let mut expected = json!({"session_id":"abc-123","slug":"fix-login","source":"claude",
            "project":"/work/app","timestamp":1709251200000_i64});
        expected
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let check = || {
            for (id, verbose, file) in [
                ("abc", false, ""),
                ("abc\x07-123", true, "- file: /logs/f.jsonl\n"),
            ] {
                let out = run_show(id, verbose, chunk, 3, None, &path).unwrap();
                out.assert_clean_output(&format!("{header}{extra}{file}\n{body}"), &expected);
            }
        };
        check();
        if chunk == Some(2) {
            for bounds in [[Some(1), None], [None, Some(2)]] {
                conn.run(
                    "UPDATE qa_chunks SET src_rowid_lo=?1, src_rowid_hi=?2 WHERE id=2",
                    bounds,
                );
                check();
            }
        }
    }

    for id in ["abc-789", "abc\x07-456", "%_\\", "w1"] {
        conn.seed_session(id);
    }
    conn.run(
        "UPDATE sessions SET slug=char(27)||']0;TITLE'||char(7)||'other' WHERE session_id=?1",
        ["abc\x07-456"],
    );
    let literal = "%_\\";
    conn.run(
        "UPDATE sessions SET source='bogus' WHERE session_id=?1",
        [literal],
    );
    let out = run_show(literal, false, None, 0, None, &path).unwrap();
    assert_eq!(out.data["session_id"], literal);
    assert!(out.markdown.contains("- source: claude\n"));
    assert_eq!(out.data["source"], "claude");
    assert_eq!(out.data["messages"], json!([]));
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
        let error = run_show(id, false, chunk, 0, None, &path).unwrap_err();
        assert!(
            matches!(error.downcast_ref(), Some(RecallError::Usage(message)) if message == expected),
            "{error:#}"
        );
    }
    conn.batch("UPDATE sessions SET project=NULL WHERE session_id='abc-789'");
    let err = run_show("abc", false, None, 0, None, &path).unwrap_err();
    assert_eq!(
        err.to_string(),
        "Invalid column type Null at index: 3, name: project"
    );
}

#[test]
fn only_displayed_messages_must_be_readable() {
    let (_dir, conn) = db::setup_test_db();
    conn.seed_session("s1");
    conn.batch("INSERT INTO messages (rowid, session_id, role, text) VALUES (1, 's1', 'user', 'q'), (2, 's1', 'assistant', 'outside');
        INSERT INTO qa_chunks (id, session_id, content, src_rowid_lo, src_rowid_hi) VALUES (1, 's1', 'q', 1, 1);");
    for (bad_row, column, index) in [(2, "role", 1), (2, "text", 2), (0, "text", 2)] {
        conn.run(
            "UPDATE messages SET rowid=?1 WHERE text='outside'",
            [bad_row],
        );
        conn.batch(&format!(
            "UPDATE messages SET {column} = NULL WHERE rowid={bad_row}"
        ));
        let out = show(&conn, "s1", Some(1), 0, false, None).unwrap();
        assert_eq!(
            out.data["messages"],
            json!([{"rowid":1,"role":"user","text":"q","in_chunk":true}])
        );
        for chunk in [None, Some(1)] {
            let error = show(&conn, "s1", chunk, 1, false, None).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("Invalid column type Null at index: {index}, name: {column}")
            );
        }
        conn.batch(&format!(
            "UPDATE messages SET {column} = 'outside' WHERE rowid={bad_row}"
        ));
    }
}

#[test]
fn window_counts_session_messages_and_requires_a_matching_row() {
    let (_dir, conn) = db::setup_test_db();
    conn.seed_session("s1");
    conn.batch(
        "INSERT INTO messages (rowid, session_id, role, text) VALUES
        (1, 's1', 'user', 'before'), (9, 'other', 'user', 'skip'),
        (10, 's1', 'assistant', 'answer'), (25, 's1', 'user', 'after');
        INSERT INTO qa_chunks (id, session_id, content, src_rowid_lo, src_rowid_hi) VALUES
        (1, 's1', 'answer', 10, 10), (2, 's1', 'missing', 9, 9);",
    );
    let messages =
        |id| show(&conn, "s1", Some(id), 1, false, None).unwrap().data["messages"].take();
    assert_eq!(
        messages(1),
        json!([
            {"rowid":1,"role":"user","text":"before","in_chunk":false},
            {"rowid":10,"role":"assistant","text":"answer","in_chunk":true},
            {"rowid":25,"role":"user","text":"after","in_chunk":false}
        ])
    );
    assert_eq!(messages(2), json!([]));
}
