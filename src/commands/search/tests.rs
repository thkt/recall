use crate::embedding::EmbedError;
use crate::model::DegradedReason;
use crate::test_support::TestSql as _;
use crate::test_support::counts::{
    AUTOMATED_EXCLUDED_NOTE, INCOMPLETE_RESULTS_NOTE, MODEL_NOT_INSTALLED_NOTE,
};
use std::io::{BufRead, BufReader};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tracing_subscriber::util::SubscriberInitExt as _;

use crate::commands::open_or_create_db;
use crate::db;
use crate::output::render_text_notes;
use crate::test_support::{
    QueryEmbedder, bare_empty_db, claude, command_index, expected_s1, failing_model, mock_loader,
    search_command, seed_healthy_index, seed_text_vector, test_process,
};

use super::*;

fn assert_text_hit(out: &CommandOutput, excerpt: &str, notes: &[&str]) {
    let (data, markdown) = expected_s1(excerpt, None);
    out.assert_output(&markdown, &data, !notes.is_empty(), notes);
    let expected: String = notes.iter().map(|note| format!("note: {note}\n")).collect();
    assert_eq!(render_text_notes(out), expected);
}

fn authentication_index() -> (tempfile::TempDir, PathBuf) {
    command_index(|conn| {
        conn.seed_session("s1");
        conn.seed_message("s1", "user", "authentication flow");
        conn.seed_session("auto");
        conn.seed_message("auto", "user", "automatedword");
        conn.batch("UPDATE sessions SET session_type='automated' WHERE session_id='auto'");
    })
}

#[test]
fn text_only_search_reports_matches_model_failures_and_excluded_sessions() {
    let (_dir, path) = authentication_index();
    let unavailable =
        "semantic search unavailable: embedding model unavailable; results from text search only";
    let path = Some(path);
    let hit = expected_s1("**authentication** flow", None);
    let empty = (
        serde_json::json!({"results":[]}),
        "No matching sessions found.".to_owned(),
    );
    let missing = Err(DegradedReason::NotInstalled);
    let failed = Err(DegradedReason::ProbeFailed);
    for (query, loaded, (results, text), note) in [
        (
            "authentication",
            missing,
            &hit,
            Some(MODEL_NOT_INSTALLED_NOTE),
        ),
        ("authentication", failed, &hit, Some(unavailable)),
        ("authentication", runtime_failing_loader(), &hit, None),
        ("kubernetes", mock_loader(), &empty, None),
        (
            "automatedword",
            mock_loader(),
            &empty,
            Some(AUTOMATED_EXCLUDED_NOTE),
        ),
        (
            "   ",
            Err(DegradedReason::ProbeFailed),
            &empty,
            Some(unavailable),
        ),
    ] {
        let degraded = loaded.is_err();
        let out = run_search_with(search_command(query), &path, || loaded).unwrap();
        out.assert_output(text, results, degraded, note.as_slice());
        let printed = note
            .filter(|_| !degraded)
            .map(|s| format!("note: {s}\n"))
            .unwrap_or_default();
        assert_eq!(render_text_notes(&out), printed);
    }
}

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
            "    > Q: authentication\n    > {long}\n    inspect: recall show {id} --chunk 42 --window 3\n\n",
            "[2] 2024-03-01 | fix-login | app [codex]\n    /work/app\n    ID: b\n    Parent: parent\n",
            "    > authentication failed\n    > at login\n    inspect: recall show b --chunk 7 --window 3\n\n",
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
          "inspect":"recall show b --chunk 7 --window 3" },
        { "session_id":"c", "project":"", "slug":"auth-talk", "source":"claude",
          "timestamp":1709251200000_i64, "chunk":null, "excerpt":"**authentication** flow di...", "inspect":"recall show c" },
    ]});
    let path = Some(path);
    for (loaded, notes) in [
        (mock_loader(), &[][..]),
        (
            Err(DegradedReason::NotInstalled),
            &[MODEL_NOT_INSTALLED_NOTE][..],
        ),
    ] {
        let out = run_search_with(search_command("authentication"), &path, || loaded).unwrap();
        out.assert_output(&markdown, &data, !notes.is_empty(), notes);
    }
}

#[test]
fn search_leaves_empty_indexes_and_pending_chunks_unmodified() {
    let dir = tempfile::tempdir().unwrap();
    let path = Some(bare_empty_db(dir.path()));
    let search = |loader: fn() -> EmbedderLoad| {
        run_search_with(search_command("anything"), &path, loader).unwrap()
    };
    let empty = serde_json::json!({"results":[]});
    for create_tables in [false, true] {
        if create_tables {
            drop(open_or_create_db(path.as_deref().unwrap()).unwrap());
        }
        let out = search(no_load);
        out.assert_clean_output("", &empty);
    }
    let conn = open_or_create_db(path.as_deref().unwrap()).unwrap();
    conn.seed_session("s1");
    conn.seed_chunk(1, "pending content");
    let out = search(mock_loader);
    out.assert_clean_output("No matching sessions found.", &empty);
    conn.assert_count("vec_chunks", 0);
}

fn runtime_failing_loader() -> EmbedderLoad {
    Ok(failing_model())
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

        assert_text_hit(&out, "", &[]);
    }
}

#[test]
fn search_whose_vector_query_fails_prints_a_text_only_note_to_a_text_reader_with_the_text_match() {
    let (_dir, db_path) = command_index(|conn| {
        seed_healthy_index(conn);
        conn.seed_message("s1", "user", "healthy chunk");
    });

    let out = run_search_with(
        search_command("healthy"),
        &Some(db_path),
        runtime_failing_loader,
    )
    .unwrap();

    assert_text_hit(
        &out,
        "**healthy** chunk",
        &["semantic search unavailable: vector query failed at runtime; results are text-only"],
    );
}

#[test]
fn a_skipped_session_degrades_search_only_if_it_could_reach_the_cutoff() {
    for (skipped, notes) in [
        (
            "authentication retry logic for the session refresh path in the gateway service",
            &[][..],
        ),
        ("authentication", &[INCOMPLETE_RESULTS_NOTE][..]),
    ] {
        let (_dir, db_path) = command_index(|conn| {
            conn.seed_session("s1");
            conn.batch("INSERT INTO messages (session_id, role, text) VALUES ('s1','user','authentication');
                 INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime)
                 VALUES ('weird','gemini','/f','/p','slug',0,0);");
            conn.seed_message("weird", "user", skipped);
        });
        let mut args = search_command("authentication");
        args.options.limit = 1;
        let out = run_search_with(args, &Some(db_path), mock_loader).unwrap();
        assert_text_hit(&out, "**authentication**", notes);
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
#[should_panic(expected = "model load panicked while the text search ran")]
fn search_whose_model_load_panics_passes_the_original_panic_message_to_the_caller() {
    let (_dir, db_path) = authentication_index();

    let _ = run_search_with(search_command("authentication"), &Some(db_path), || {
        panic!("model load panicked while the text search ran")
    });
}

#[test]
fn a_query_without_tokens_searches_text_only_without_degrading_or_a_note() {
    let (_dir, path) = command_index(|conn| {
        seed_healthy_index(conn);
        conn.seed_message("s1", "user", "healthy chunk");
    });
    let path = Some(path);
    let search = |load: fn() -> EmbedderLoad| {
        run_search_with(search_command("healthy"), &path, load).unwrap()
    };
    let text_only = search(|| Err(DegradedReason::NotInstalled));
    let out = search(|| Ok(Arc::new(QueryEmbedder(|_: &str| Err(EmbedError::NoTokens)))));
    assert!(!out.degraded);
    assert!(out.notes.is_empty(), "{:?}", out.notes);
    assert_eq!(out.data, text_only.data);
    assert_eq!(out.data["results"].as_array().unwrap().len(), 1);
    assert!(!search(runtime_failing_loader).notes.is_empty());
}
