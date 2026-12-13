use super::*;
use crate::db;
use crate::model::DegradedReason;

use crate::test_support::TestSql as _;
use crate::test_support::{
    claude, command_index, counts::MODEL_NOT_INSTALLED_NOTE, expected_s1, mock_loader,
    search_command, seed_healthy_index, seed_text_vector, seed_unrecorded_vector, test_process,
};
use std::io::{BufRead, BufReader};
use std::os::unix::net::UnixStream;
use std::sync::Mutex;
use std::time::Duration;
use tracing_subscriber::util::SubscriberInitExt as _;

#[test]
fn tied_search_rows_keep_their_order_fields_excerpts_and_inspect_commands() {
    let id = "a1b2c3d4-e5f6-7890-1234-567890abcdef";
    let raw_id = format!("{id}\x1b]open");
    let long = "A: use short-lived JWT access tokens, rotate the refresh token on every use, keep it in an httpOnly cookie, and check the signature and the expiry of the access token on every request before the handler runs, then log each refresh with the client id so that a reused refresh token revokes every token issued from the same login";
    let (_dir, path) = command_index(|conn| {
        conn.batch("INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp) VALUES
              ('c', 'claude', '/subagents/c.jsonl', '', 'auth-talk', 1709251200000),
              ('b' || char(7), 'codex', '/logs/par' || char(27) || '[31ment/subagents/inner/subagents/b.jsonl',
               '/work/' || char(27) || ']0;PROJ' || char(7) || 'app', 'fix-' || char(27) || '[1mlogin', 1709251200000);
             INSERT INTO qa_chunks (id, session_id, content, src_rowid_lo, src_rowid_hi) VALUES
              (7, 'b' || char(7), ' authentication ' || char(27) || '[31mfailed' || char(27) || '[0m' || char(10) || 'at login' || char(7) || ' ', 2, 2);");
        conn.run("INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp)
             VALUES (?1, 'claude', '/logs/a.jsonl', '/home/me/other', 'add-login-tests', 1709251200000)", [&raw_id]);
        for session in ["c", "b\x07", &raw_id] {
            conn.seed_message(session, "user", "authentication flow discussion");
        }
        conn.run("INSERT INTO qa_chunks (id, session_id, content, src_rowid_lo, src_rowid_hi) VALUES (42, ?1, ?2, 3, 3)", [&raw_id, &format!("Q: authentication\n{long}")]);
    });
    let markdown = format!(
        concat!(
            "Found 3 sessions:\n\n[1] 2024-03-01 | add-login-tests | other [claude]\n    /home/me/other\n    ID: {id}\n",
            "    > Q: authentication\n    > {long}\n    inspect: recall show {id} --chunk 42 --window 0 --verify d621091cc6f1bc1b10680ab0e75f1e44e6a82d657c56f000cf3048b8c0f8fc39\n\n",
            "[2] 2024-03-01 | fix-login | app [codex]\n    /work/app\n    ID: b\n    Parent: parent\n",
            "    > authentication failed\n    > at login\n    inspect: recall show b --chunk 7 --window 0 --verify cdc0d201b42c0bdef2b708e876a0348980f4de7d1bf7a49a7d864448589666bd\n\n",
            "[3] 2024-03-01 | auth-talk | unknown [claude]\n    ID: c\n",
            "    > **authentication** flow di...\n    inspect: recall show c\n\n",
        ),
        id = id,
        long = long
    );
    let data = serde_json::json!({"results": [
        { "session_id":id, "project":"/home/me/other", "slug":"add-login-tests", "source":"claude",
          "timestamp":1709251200000_i64, "chunk":42, "excerpt":format!("Q: authentication\n{long}"),
          "inspect":format!("recall show {id}") },
        { "session_id":"b", "project":"/work/app", "slug":"fix-login", "source":"codex",
          "timestamp":1709251200000_i64, "chunk":7, "excerpt":" authentication failed\nat login ",
          "inspect":"recall show b --chunk 7 --window 0 --verify cdc0d201b42c0bdef2b708e876a0348980f4de7d1bf7a49a7d864448589666bd" },
        { "session_id":"c", "project":"", "slug":"auth-talk", "source":"claude",
          "timestamp":1709251200000_i64, "chunk":null, "excerpt":"**authentication** flow di...", "inspect":"recall show c" },
    ]});
    let path = Some(path);
    let run = || run_search_with(search_command("authentication"), &path, no_load).unwrap();
    run().assert_clean_output(&markdown, &data);
    let conn = db::open_existing_db(path.as_ref().unwrap()).unwrap();
    seed_unrecorded_vector(&conn, 42, "previous owner");
    run().assert_clean_output(&markdown, &data);
    conn.batch("UPDATE qa_chunks SET embedded = 1 WHERE id = 42");
    let mut replies = search_command("authentication");
    replies.options.question = Some("authentication".into());
    let scoped = run_search_with(replies, &path, no_load).unwrap();
    assert_eq!(scoped.data["results"], serde_json::json!([]));
    let out = run_search_with(search_command("authentication"), &path, || {
        Err(DegradedReason::NotInstalled)
    })
    .unwrap();
    out.assert_output(&markdown, &data, true, &[MODEL_NOT_INSTALLED_NOTE]);
}

fn no_load() -> EmbedderLoad {
    panic!("this search must not load the embedder")
}

#[test]
fn search_by_file_without_a_query_lists_its_session_without_loading_the_model() {
    for unreadable_identity in [false, true] {
        let (_dir, db_path) = command_index(|conn| {
            conn.seed_session("s1");
            conn.seed_session_file("s1", "/proj/a.rs");
            if unreadable_identity {
                conn.batch("ALTER TABLE embedding_identity RENAME COLUMN fingerprint TO broken");
            }
        });

        let mut args = search_command("");
        args.query = None;
        args.options.file = Some("/proj/a.rs".to_owned());
        let out = run_search_with(args, &Some(db_path), no_load).unwrap();

        let (data, markdown) = expected_s1("", None);
        out.assert_clean_output(&markdown, &data);
    }
}

#[test]
fn text_search_starts_before_model_loading_finishes_and_shows_vector_only_matches() {
    const CHILD: &str = "__RECALL_PARALLEL_SEARCH_CHILD";
    if env::var_os(CHILD).is_none() {
        let test = "commands::search::tests::text_search_starts_before_model_loading_finishes_and_shows_vector_only_matches";
        let output = test_process(test).env(CHILD, "1").output().unwrap();
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains(test),
            "{output:?}"
        );
        return;
    }

    let id = "0f9e8d7c-6b5a-4321-fedc-ba9876543210";
    let (_dir, path) = command_index(|conn| {
        conn.run(
            "INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime)
             VALUES (?1, 'claude', '/f', '/proj', 'garden-notes', 1709251200000, 0.0)",
            [id],
        );
        conn.run("INSERT INTO qa_chunks (id, session_id, content, timestamp) VALUES (7, ?1, 'authentication', 1709251200000)", [id]);
        seed_text_vector(conn, 7, "authentication");
    });
    let (data, markdown) = claude::search_results(
        "proj",
        "authentication",
        [claude::ExpectedHit {
            id,
            slug: "garden-notes",
            chunk: Some(7),
            date: "2024-03-01",
            timestamp: 1709251200000,
        }],
    );
    for has_unrelated_message in [false, true] {
        if has_unrelated_message {
            db::open_existing_db(&path).unwrap().run("INSERT INTO messages (session_id,role,text) VALUES (?1,'user','gardening and weather notes')", [id]);
        }
        let (reader, writer) = UnixStream::pair().unwrap();
        reader
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let _trace = tracing_subscriber::fmt()
            .with_env_filter("recall::model=debug")
            .with_ansi(false)
            .with_writer(Mutex::new(writer))
            .set_default();
        let out = run_search_with(
            search_command("authentication"),
            &Some(path.clone()),
            || {
                let mut events = BufReader::new(&reader).lines().map(Result::unwrap);
                assert!(events.any(|line| line.contains(r#"stage="keyword search""#)));
                mock_loader()
            },
        )
        .unwrap();
        out.assert_clean_output(&markdown, &data);
    }
}

#[test]
#[should_panic(expected = "model load panicked")]
fn loader_panics_are_not_silenced() {
    let (_dir, path) = command_index(seed_healthy_index);
    let _ = run_search_with(search_command("question"), &Some(path), || {
        panic!("model load panicked")
    });
}

#[test]
fn a_literal_name_skips_the_model_but_plain_search_can_find_a_renamed_decision() {
    let (_dir, path) = command_index(|conn| {
        conn.seed_session("old");
        conn.seed_session("new");
        conn.seed_message("old", "user", "Orion closes at 18:00");
        conn.seed_message("new", "user", "Atlas now closes at 16:00");
        conn.batch("INSERT INTO qa_chunks (id, session_id, content) VALUES (1, 'new', 'Atlas now closes at 16:00')");
        seed_text_vector(conn, 1, "Orion");
    });
    let path = Some(path);
    let quoted = run_search_with(search_command(r#""Orion""#), &path, no_load).unwrap();
    assert!(!quoted.degraded);
    let hits = quoted.data["results"].as_array().unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["session_id"], "old");

    let plain = run_search_with(search_command("Orion"), &path, mock_loader).unwrap();
    assert!(!plain.degraded);
    let hits = plain.data["results"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    assert!(hits.iter().any(|h| h["session_id"] == "old"));
    assert!(
        hits.iter()
            .any(|h| h["session_id"] == "new" && h["excerpt"] == "Atlas now closes at 16:00")
    );
}

#[test]
fn turn_matches_require_text_even_when_an_unrelated_vector_matches() {
    let query = "Orion approved";
    let (_dir, path) = command_index(|conn| {
        conn.seed_session("pair");
        conn.seed_session("vector");
        conn.seed_message("pair", "user", "Orion");
        conn.seed_message("pair", "assistant", "approved");
        conn.batch(
            "INSERT INTO qa_chunks (id, session_id, content) VALUES (1, 'vector', 'unrelated')",
        );
        seed_text_vector(conn, 1, query);
    });
    let path = Some(path);
    let mut args = search_command(query);
    args.turn = true;
    let out = run_search_with(args, &path, no_load).unwrap();
    assert!(!out.degraded);
    let hits = out.data["results"].as_array().unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["session_id"], "pair");
    assert_eq!(hits[0]["inspect"], "recall show pair");
    let plain = run_search_with(search_command(query), &path, mock_loader).unwrap();
    assert_eq!(plain.data["results"][0]["session_id"], "vector");
}
