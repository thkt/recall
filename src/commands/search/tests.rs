use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use crate::commands::open_or_create_db;
use crate::output::render_text_notes;
use crate::test_support::{
    assert_healthy_chunk_result, bare_empty_db, command_index, mock_loader, printed_envelope,
    search_command, seed_healthy_index, vec_chunk_count,
};
use crate::{db, embedder};

use super::*;

const AUTHENTICATION_FLOW_MATCH_MARKDOWN: &str = "Found 1 sessions:\n\n[1] 1970-01-01 | slug | p [claude]\n    /p\n    ID: s1\n    > **authentication** flow\n    inspect: recall show s1\n\n";

fn assert_envelope(
    out: &CommandOutput,
    results: &serde_json::Value,
    degraded: bool,
    notes: &[&str],
) {
    assert_eq!(
        printed_envelope(out),
        serde_json::json!({
            "data": { "results": results }, "degraded": degraded, "notes": notes,
        })
    );
}

fn expected_s1(excerpt: &str, chunk: Option<i64>, inspect: &str) -> serde_json::Value {
    serde_json::json!([{
        "chunk": chunk, "excerpt": excerpt, "inspect": inspect,
        "project": "/p", "session_id": "s1", "slug": "slug", "source": "claude", "timestamp": 0,
    }])
}

fn search_authentication_in(
    sql: &str,
    load: impl FnOnce() -> EmbedderLoad + Send,
) -> CommandOutput {
    let (_dir, path) = command_index(|conn| conn.execute_batch(sql).unwrap());
    run_search_with(search_command("authentication"), &Some(path), load).unwrap()
}

fn authentication_index() -> (tempfile::TempDir, PathBuf) {
    command_index(|conn| {
        db::seed_session(conn, "s1");
        conn.execute_batch("INSERT INTO messages (session_id, role, text) VALUES ('s1', 'user', 'authentication flow')").unwrap();
    })
}

#[test]
fn excluding_an_automated_match_adds_a_note_and_keeps_search_healthy() {
    let out = search_authentication_in(
        "INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime, session_type)
         VALUES ('auto', 'claude', '/log', '/p', 'auto', 0, 0, 'automated');
         INSERT INTO messages (session_id, role, text) VALUES ('auto', 'user', 'authentication');",
        mock_loader,
    );
    assert_envelope(
        &out,
        &serde_json::json!([]),
        false,
        &[
            "1 automated session(s) matching this search were excluded by default; use --include-automated to include them",
        ],
    );
}

#[test]
fn an_index_without_vectors_reports_text_matches_and_the_model_load_reason() {
    let (_dir, path) = authentication_index();
    let missing = "semantic search unavailable: embedding model not installed; run `recall model download` to enable semantic search";
    let unavailable =
        "semantic search unavailable: embedding model unavailable; results from text search only";
    let path = Some(path);
    let hit = (
        expected_s1("**authentication** flow", None, "recall show s1"),
        AUTHENTICATION_FLOW_MATCH_MARKDOWN,
    );
    let empty = (serde_json::json!([]), "No matching sessions found.");
    for (query, loaded, (results, text), notes) in [
        (
            "authentication",
            Err(DegradedReason::NotInstalled),
            &hit,
            &[missing][..],
        ),
        (
            "authentication",
            Err(DegradedReason::ProbeFailed),
            &hit,
            &[unavailable],
        ),
        ("authentication", runtime_failing_loader(), &hit, &[]),
        ("kubernetes", mock_loader(), &empty, &[]),
        (
            "   ",
            Err(DegradedReason::ProbeFailed),
            &empty,
            &[unavailable],
        ),
    ] {
        let out = run_search_with(search_command(query), &path, || loaded).unwrap();
        assert_eq!(out.markdown, *text);
        assert_envelope(&out, results, !notes.is_empty(), notes);
        assert_eq!(render_text_notes(&out), "");
    }
}

#[test]
fn tied_search_rows_keep_their_order_fields_excerpts_and_inspect_commands() {
    let id = "a1b2c3d4-e5f6-7890-1234-567890abcdef";
    let raw_id = format!("{id}\x1b]open");
    let long = "A: use short-lived JWT access tokens, rotate the refresh token on every use, keep it in an httpOnly cookie, and check the signature and the expiry of the access token on every request before the handler runs, then log each refresh with the client id so that a reused refresh token revokes every token issued from the same login";
    let (_dir, path) = command_index(|conn| {
        conn.execute_batch(
            "INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp) VALUES
              ('c', 'claude', '/subagents/c.jsonl', '', 'auth-talk', 1709251200000),
              ('b' || char(7), 'codex', '/logs/par' || char(27) || '[31ment/subagents/inner/subagents/b.jsonl',
               '/work/' || char(27) || ']0;PROJ' || char(7) || 'app', 'fix-' || char(27) || '[1mlogin', 1709251200000);
             INSERT INTO qa_chunks (id, session_id, content, src_rowid_lo, src_rowid_hi) VALUES
              (7, 'b' || char(7), ' authentication ' || char(27) || '[31mfailed' || char(27) || '[0m' || char(10) || 'at login' || char(7) || ' ', 2, 2);",
        ).unwrap();
        conn.execute(
            "INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp)
             VALUES (?1, 'claude', '/logs/a.jsonl', '/home/me/other', 'add-login-tests', 1709251200000)", [&raw_id],
        ).unwrap();
        for session in ["c", "b\x07", &raw_id] {
            conn.execute("INSERT INTO messages (session_id, role, text) VALUES (?1, 'user', 'authentication flow discussion')", [session]).unwrap();
        }
        conn.execute(
            "INSERT INTO qa_chunks (id, session_id, content, src_rowid_lo, src_rowid_hi) VALUES (42, ?1, ?2, 3, 3)",
            [&raw_id, &format!("Q: authentication\n{long}")],
        ).unwrap();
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
    let rows = serde_json::json!([
        { "session_id":id, "project":"/home/me/other", "slug":"add-login-tests", "source":"claude",
          "timestamp":1709251200000_i64, "chunk":42, "excerpt":format!("Q: authentication\n{long}"),
          "inspect":format!("recall show {id}") },
        { "session_id":"b", "project":"/work/app", "slug":"fix-login", "source":"codex",
          "timestamp":1709251200000_i64, "chunk":7, "excerpt":" authentication failed\nat login ",
          "inspect":"recall show b --chunk 7 --window 3" },
        { "session_id":"c", "project":"", "slug":"auth-talk", "source":"claude",
          "timestamp":1709251200000_i64, "chunk":null, "excerpt":"**authentication** flow di...", "inspect":"recall show c" },
    ]);
    let path = Some(path);
    let missing = "semantic search unavailable: embedding model not installed; run `recall model download` to enable semantic search";
    for (loaded, notes) in [
        (mock_loader(), &[][..]),
        (Err(DegradedReason::NotInstalled), &[missing][..]),
    ] {
        let out = run_search_with(search_command("authentication"), &path, || loaded).unwrap();
        assert_eq!(out.markdown, markdown);
        assert_envelope(&out, &rows, !notes.is_empty(), notes);
    }
}

#[test]
fn search_without_sessions_returns_no_results_without_loading_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let path = Some(bare_empty_db(dir.path()));
    for create_tables in [false, true] {
        if create_tables {
            drop(open_or_create_db(path.as_deref().unwrap()).unwrap());
        }
        let out = run_search_with(search_command("anything"), &path, no_load).unwrap();
        assert_eq!(out.markdown, "");
        assert_envelope(&out, &serde_json::json!([]), false, &[]);
    }
}

#[test]
fn search_with_a_loaded_model_leaves_a_pending_chunk_unembedded() {
    let (_dir, db_path) = command_index(|conn| {
        db::seed_session(conn, "s1");
        db::seed_chunk(conn, 1, "pending content");
    });

    run_search_with(
        search_command("anything"),
        &Some(db_path.clone()),
        mock_loader,
    )
    .unwrap();

    let conn = open_or_create_db(&db_path).unwrap();
    assert_eq!(
        vec_chunk_count(&conn),
        0,
        "search must not embed: vec_chunks stays empty even with an embedder present"
    );
}

fn runtime_failing_loader() -> Result<Arc<dyn Embed>, DegradedReason> {
    Ok(Arc::new(embedder::MockEmbedder::failing_after(0)) as Arc<dyn Embed>)
}

fn no_load() -> Result<Arc<dyn Embed>, DegradedReason> {
    panic!("this search must not load the embedder")
}

#[test]
fn search_by_file_without_a_query_lists_its_session_without_loading_the_model() {
    for unreadable_identity in [false, true] {
        let (_dir, db_path) = command_index(|conn| {
            db::seed_session(conn, "s1");
            db::seed_session_file(conn, "s1", "/proj/a.rs");
            if unreadable_identity {
                conn.execute_batch(
                    "ALTER TABLE embedding_identity RENAME COLUMN fingerprint TO broken",
                )
                .unwrap();
            }
        });

        let out = run_search_with(
            SearchArgs {
                query: None,
                file: Some("/proj/a.rs".to_owned()),
                ..search_command("")
            },
            &Some(db_path),
            no_load,
        )
        .unwrap();

        assert_eq!(
            out.markdown,
            concat!(
                "Found 1 sessions:\n",
                "\n",
                "[1] 1970-01-01 | slug | p [claude]\n",
                "    /p\n",
                "    ID: s1\n",
                "    inspect: recall show s1\n",
                "\n",
            )
        );
        assert_envelope(&out, &expected_s1("", None, "recall show s1"), false, &[]);
    }
}

#[test]
fn search_whose_vector_query_fails_prints_a_text_only_note_to_a_text_reader_with_the_text_match() {
    let (_dir, db_path) = command_index(|conn| {
        seed_healthy_index(conn);
        conn.execute(
            "INSERT INTO messages (session_id, role, text) VALUES ('s1', 'user', 'healthy chunk')",
            [],
        )
        .unwrap();
    });

    let out = run_search_with(
        search_command("healthy"),
        &Some(db_path),
        runtime_failing_loader,
    )
    .unwrap();

    assert_eq!(
        out.markdown,
        concat!(
            "Found 1 sessions:\n",
            "\n",
            "[1] 1970-01-01 | slug | p [claude]\n",
            "    /p\n",
            "    ID: s1\n",
            "    > healthy chunk\n",
            "    inspect: recall show s1\n",
            "\n",
        )
    );
    assert_envelope(
        &out,
        &expected_s1("healthy chunk", None, "recall show s1"),
        true,
        &["semantic search unavailable: vector query failed at runtime; results are text-only"],
    );
    assert_eq!(
        render_text_notes(&out),
        "note: semantic search unavailable: vector query failed at runtime; results are text-only\n"
    );
}

#[test]
fn a_skipped_session_degrades_search_only_if_it_could_reach_the_cutoff() {
    let incomplete_note = "results may be incomplete: some matched sessions that could have ranked in these results were excluded because their index rows were unreadable or carry an unrecognized source; for unreadable rows, run `recall index` to rebuild";
    for (skipped, notes) in [
        (
            "authentication retry logic for the session refresh path in the gateway service",
            &[][..],
        ),
        ("authentication", &[incomplete_note][..]),
    ] {
        let (_dir, db_path) = command_index(|conn| {
            db::seed_session(conn, "s1");
            conn.execute_batch(
                "INSERT INTO messages (session_id, role, text) VALUES ('s1','user','authentication');
                 INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime)
                 VALUES ('weird','gemini','/f','/p','slug',0,0);",
            ).unwrap();
            conn.execute(
                "INSERT INTO messages (session_id, role, text) VALUES ('weird','user',?1)",
                [skipped],
            )
            .unwrap();
        });
        let out = run_search_with(
            SearchArgs {
                limit: 1,
                ..search_command("authentication")
            },
            &Some(db_path),
            mock_loader,
        )
        .unwrap();
        assert_eq!(
            out.markdown,
            concat!(
                "Found 1 sessions:\n\n[1] 1970-01-01 | slug | p [claude]\n    /p\n    ID: s1\n",
                "    > **authentication**\n    inspect: recall show s1\n\n",
            )
        );
        assert_envelope(
            &out,
            &expected_s1("**authentication**", None, "recall show s1"),
            !notes.is_empty(),
            notes,
        );
    }
}

#[test]
fn search_shows_a_vector_only_match_with_its_closest_chunk_and_a_chunk_inspect_line() {
    let (_dir, db_path) = command_index(|conn| {
        conn.execute_batch(
            "INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime)
                 VALUES ('0f9e8d7c-6b5a-4321-fedc-ba9876543210', 'claude', '/f', '/proj', 'garden-notes', 1709251200000, 0.0);
             INSERT INTO messages (session_id, role, text)
                 VALUES ('0f9e8d7c-6b5a-4321-fedc-ba9876543210', 'user', 'gardening and weather notes');
             INSERT INTO qa_chunks (id, session_id, content, timestamp)
                 VALUES (7, '0f9e8d7c-6b5a-4321-fedc-ba9876543210', 'authentication', 1709251200000);",
        )
        .unwrap();
        let embedding = embedder::MockEmbedder::deterministic_vector("authentication");
        conn.execute(
            "INSERT INTO vec_chunks (embedding, chunk_id, sub_idx) VALUES (vec_int8(?1), 7, 0)",
            [embedder::quantize_int8(&embedding)],
        )
        .unwrap();
    });

    let out = run_search_with(
        search_command("authentication"),
        &Some(db_path),
        mock_loader,
    )
    .unwrap();

    assert_eq!(
        out.markdown,
        concat!(
            "Found 1 sessions:\n",
            "\n",
            "[1] 2024-03-01 | garden-notes | proj [claude]\n",
            "    /proj\n",
            "    ID: 0f9e8d7c-6b5a-4321-fedc-ba9876543210\n",
            "    > authentication\n",
            "    inspect: recall show 0f9e8d7c-6b5a-4321-fedc-ba9876543210 --chunk 7 --window 3\n",
            "\n",
        )
    );
    assert_envelope(
        &out,
        &serde_json::json!([{
            "chunk": 7,
            "excerpt": "authentication",
            "inspect": "recall show 0f9e8d7c-6b5a-4321-fedc-ba9876543210 --chunk 7 --window 3",
            "project": "/proj",
            "session_id": "0f9e8d7c-6b5a-4321-fedc-ba9876543210",
            "slug": "garden-notes",
            "source": "claude",
            "timestamp": 1709251200000_i64,
        }]),
        false,
        &[],
    );
}

#[test]
fn search_starts_the_text_search_before_the_model_finishes_loading_and_returns_hybrid_results() {
    let (_dir, db_path) = command_index(seed_healthy_index);
    let (keyword_search_started, keyword_search_start) = mpsc::channel();

    let out = run_search_observing_keyword_search(
        search_command("healthy chunk"),
        &Some(db_path),
        move || match keyword_search_start.recv_timeout(Duration::from_secs(10)) {
            Ok(()) => Ok(Arc::new(embedder::MockEmbedder::new()) as Arc<dyn Embed>),
            Err(mpsc::RecvTimeoutError::Timeout | mpsc::RecvTimeoutError::Disconnected) => {
                Err(DegradedReason::ProbeFailed)
            }
        },
        move || {
            let _ = keyword_search_started.send(());
        },
    )
    .unwrap();

    assert_healthy_chunk_result(&out);
}

#[test]
#[should_panic(expected = "model load panicked while the text search ran")]
fn search_whose_model_load_panics_passes_the_original_panic_message_to_the_caller() {
    let (_dir, db_path) = authentication_index();

    let _ = run_search_with(search_command("authentication"), &Some(db_path), || {
        panic!("model load panicked while the text search ran")
    });
}
