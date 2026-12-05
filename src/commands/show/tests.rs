use crate::test_support::TestSql as _;
use serde_json::json;

use crate::commands::open_or_create_db;
use crate::db;
use crate::test_support::command_index;

use super::*;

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
        conn.seed_session("a");
        conn.seed_session("b");
        for (role, text) in turns {
            conn.run(
                "INSERT INTO messages (session_id, role, text)
                 VALUES ('a', ?1, ?2), ('b', 'user', 'other session')",
                [role, text],
            );
        }
        conn.batch(
            "INSERT INTO qa_chunks (id, session_id, content, src_rowid_lo, src_rowid_hi) VALUES
             (1, 'a', 'multi', 7, 9), (2, 'a', 'single', 7, 7), (3, 'a', 'only in b', 4, 4),
             (4, 'a', 'past end', 100, 101), (5, 'a', 'reversed', 11, 5);",
        );
        conn.run(
            "INSERT INTO qa_chunks (id, session_id, content) VALUES (6, 'a', ?1)",
            [&over],
        );
    });
    let rowids = [1_usize, 3, 5, 7, 9, 11, 13];
    for (chunk, lo, hi) in [(1, 7, 9), (2, 7, 7), (3, 4, 4), (4, 100, 101), (5, 11, 5)] {
        let bounds = lo..=hi;
        for requested in [-1_i64, 0, 1, 2, 50, 51] {
            let window = requested.clamp(0, 50) as u16;
            let verbose = window == 1;
            let out = run_show("a", verbose, Some(chunk), requested, &path).unwrap();
            let file = if verbose { "- file: /f\n" } else { "" };
            let mut markdown = format!(
                "# slug\n- session_id: a\n- date: 1970-01-01\n- project: /p\n- source: claude\n- chunk: {chunk}\n- window: {window}\n{file}\n"
            );
            let mut messages = Vec::new();
            for (i, &rowid) in rowids.iter().enumerate() {
                if !rowids
                    .iter()
                    .enumerate()
                    .any(|(j, id)| bounds.contains(id) && i.abs_diff(j) <= usize::from(window))
                {
                    continue;
                }
                let in_chunk = bounds.contains(&rowid);
                let (role, stored) = turns[i];
                let text = if rowid == 7 { &clipped } else { stored };
                let marker = if in_chunk { " (chunk)" } else { "" };
                writeln!(markdown, "## [{role}]{marker}\n{text}\n").unwrap();
                messages
                    .push(json!({"rowid":rowid, "role":role, "text":text, "in_chunk":in_chunk}));
            }
            out.assert_clean_output(
                &markdown,
                &json!({
                    "chunk":chunk, "window":window, "messages":messages, "project":"/p",
                    "session_id":"a", "slug":"slug", "source":"claude", "timestamp":0,
                }),
            );
        }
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
        let check = || {
            for (id, verbose, file) in [
                ("abc", false, ""),
                ("abc\x07-123", true, "- file: /logs/f.jsonl\n"),
            ] {
                let out = run_show(id, verbose, chunk, 3, &path).unwrap();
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
    let out = run_show(literal, false, None, 0, &path).unwrap();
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
        let error = run_show(id, false, chunk, 0, &path).unwrap_err();
        assert!(
            matches!(error.downcast_ref(), Some(RecallError::Usage(message)) if message == expected),
            "{error:#}"
        );
    }
    conn.batch("UPDATE sessions SET project=NULL WHERE session_id='abc-789'");
    let err = run_show("abc", false, None, 0, &path).unwrap_err();
    assert_eq!(
        err.to_string(),
        "Invalid column type Null at index: 3, name: project"
    );
}

#[test]
fn unreadable_saved_messages_keep_the_full_and_windowed_column_diagnostics() {
    let (_dir, conn) = db::setup_test_db();
    conn.seed_session("s1");
    conn.batch("INSERT INTO messages (rowid, session_id, role, text) VALUES (1, 's1', 'user', 'q'), (2, 's1', 'assistant', 'outside');
        INSERT INTO qa_chunks (id, session_id, content, src_rowid_lo, src_rowid_hi) VALUES (1, 's1', 'q', 1, 1);");
    for (bad_row, column, position) in [(2, "role", 0), (2, "text", 1), (0, "text", 1)] {
        conn.run(
            "UPDATE messages SET rowid=?1 WHERE text='outside'",
            [bad_row],
        );
        conn.batch(&format!(
            "UPDATE messages SET {column} = NULL WHERE rowid={bad_row}"
        ));
        for (chunk, index) in [(None, position), (Some(1), position + 1)] {
            let error = show(&conn, "s1", chunk, 0, false).unwrap_err();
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
