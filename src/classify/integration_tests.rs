use crate::test_support::{
    SessionLogs, TestSql as _, files, permissions::temporary_mode, stored_session_rows,
};
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use itertools::Itertools;
use rusqlite::Connection;
use serde_json::json;

use super::tests::labels;
use super::{open_classification_file, read_classification_origin, reclassify_sessions};
use crate::commands::classify::run_classify;
use crate::db::{Refusal, SESSIONS_V0_14, setup_test_db};
use crate::embedder::{MockEmbedder, embed_pending};
use crate::envelope::CommandOutput;
use crate::error::RecallError;
use crate::indexer::index_chunks;
use crate::parser::Source;
use crate::search::{SearchOptions, search, search_with_embedder};

fn origin(path: &Path, source: &str, id: &str) -> Result<bool, &'static str> {
    let (_, file) = open_classification_file(path);
    read_classification_origin(file?, path, Source::from_db(source), id)
}

fn preview_preserving_files(path: &Path, all: bool) -> anyhow::Result<CommandOutput> {
    let snapshot = || {
        [path.to_owned(), path.with_extension("db-wal")].map(|p| match fs::read(&p) {
            Ok(bytes) => Some((bytes, fs::metadata(p).unwrap().permissions())),
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => panic!("cannot snapshot {}: {error}", p.display()),
        })
    };
    let before = snapshot();
    let result = run_classify(all, true, path);
    assert!(
        snapshot() == before,
        "preview changed the DB or WAL at {}",
        path.display()
    );
    result
}

#[test]
fn classify_preview_preserves_the_schema_and_mtime_before_explicit_apply() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recall.db");
    let conn = Connection::open(&path).unwrap();
    conn.batch(SESSIONS_V0_14);
    conn.batch("CREATE VIRTUAL TABLE messages USING fts5(session_id UNINDEXED, role, text, tokenize='trigram');
         INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime, session_type)
             VALUES ('synthetic', 'claude', '/missing-synthetic.jsonl', '/p', 's', 0, 123, 'interactive');
         INSERT INTO messages VALUES ('synthetic', 'user', '<command-message>run</command-message>');");
    drop(conn);
    let _restore = temporary_mode(&path, 0o640);
    for (label, count) in [(Some("interactive"), 0), (None, 1)] {
        Connection::open(&path)
            .unwrap()
            .run("UPDATE sessions SET session_type = ?1", [label]);
        for all in [false, true] {
            let out = preview_preserving_files(&path, all).unwrap();
            assert_eq!(
                out.data,
                json!({"classified":count,"automated":count,"interactive":0,"dry_run":true})
            );
            assert_eq!(
                out.markdown
                    .contains("synthetic [automated] <command-message>"),
                count == 1
            );
        }
    }
    let applied = run_classify(false, false, &path).unwrap();
    assert_eq!(applied.data["automated"], 1);
    let conn = Connection::open(&path).unwrap();
    conn.assert_strings(
        "SELECT json_array(mtime, session_type) FROM sessions",
        &["[123.0,\"automated\"]"],
    );
    conn.assert_strings(
        "SELECT name FROM sqlite_master WHERE name = 'parse_diagnostics'",
        &["parse_diagnostics"],
    );
    conn.assert_strings(
        "SELECT text FROM messages",
        &["<command-message>run</command-message>"],
    );
}

#[test]
fn preview_flattens_and_limits_the_opener_to_eighty_unicode_characters() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recall.db");
    let conn = Connection::open(&path).unwrap();
    conn.batch(SESSIONS_V0_14);
    conn.batch("CREATE VIRTUAL TABLE messages USING fts5(session_id UNINDEXED, role, text, tokenize='trigram');
        INSERT INTO sessions (session_id, source, file_path) VALUES ('two' || char(10) || 'lines', 'claude', '/missing');");
    let suffix = "あ".repeat(78);
    conn.run(
        "INSERT INTO messages VALUES ('two' || char(10) || 'lines', 'user', ?1)",
        [format!("  前\n{suffix}終")],
    );
    drop(conn);
    let preview = run_classify(true, true, &path).unwrap();
    assert_eq!(
        preview.markdown,
        format!(
            "two\nlines [interactive] 前 {suffix}\ndry-run: 1 session(s) would be classified (0 automated, 1 interactive)"
        )
    );
}

#[test]
fn preview_refuses_missing_or_unsupported_schema_without_changing_db_or_wal() {
    for (ddl, unsupported) in [
        ("", false),
        (SESSIONS_V0_14, false),
        (
            "CREATE TABLE sessions (session_id TEXT, source TEXT, file_path TEXT, session_type TEXT)",
            true,
        ),
        (
            "CREATE TABLE sessions (session_id TEXT, source TEXT, file_path TEXT); CREATE TABLE messages (session_id TEXT, role TEXT, text TEXT)",
            true,
        ),
        (
            "CREATE TABLE sessions (session_id TEXT, source TEXT, file_path TEXT, session_type TEXT); CREATE TABLE messages (session_id TEXT, role TEXT)",
            true,
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("recall.db");
        Connection::open(&path).unwrap().batch(ddl);
        for all in [false, true] {
            let err = preview_preserving_files(&path, all).unwrap_err();
            if unsupported {
                assert_eq!(err.to_string(), Refusal::Unsupported.error().to_string());
            } else {
                assert!(
                    matches!(err.downcast_ref(), Some(RecallError::DataError(message))
                    if ["classify --dry-run","recall rebuild","no such"].iter().all(|s| message.contains(s)))
                );
            }
        }
    }
}
#[test]
fn provenance_classification_removes_synthetic_contamination_without_human_omissions() {
    let (logs, mut conn) = SessionLogs::with_index("claude", "side.jsonl");
    conn.batch("PRAGMA wal_checkpoint(TRUNCATE); PRAGMA wal_autocheckpoint=0;");
    let parent = "01234567-89ab-cdef-0123-456789abcdef";
    let help = "authentication help";
    let sample = "Review this sample authentication module.";
    let claimed_parent = "11111111-1111-4111-8111-111111111111";
    let mut ids = Vec::new();
    for (id, mut record, text) in [
        ("side", json!({"isSidechain":true}), help),
        ("agent-child", json!({"sessionId":parent}), help),
        (
            "agent-example",
            json!({"sessionId":claimed_parent,"agentId":"example","isSidechain":true}),
            sample,
        ),
        (
            "agent-mismatch",
            json!({"sessionId":parent,"agentId":"other","isSidechain":true}),
            sample,
        ),
        ("human", json!({"isSidechain":false}), help),
        (
            "quote",
            json!({}),
            "Explain <command-message> in authentication logs",
        ),
        (
            "unknown",
            json!({"isSidechain":"true","agentId":"worker"}),
            help,
        ),
    ] {
        let file = format!("{id}.jsonl");
        let path = if id == "agent-child" {
            logs.claude.join(parent).join("subagents").join(file)
        } else {
            logs.claude.join(file)
        };
        record["type"] = json!("user");
        record["message"] = json!({"content":text});
        files::write(&path, record.to_string());
        ids.push(id);
        if id == "agent-example" {
            assert_eq!(
                origin(&path, "claude", claimed_parent),
                Err("session ID mismatch")
            );
        }
    }
    for (id, mut meta, role, text) in [
        (
            "old-review",
            json!({"source":{"subagent":{"other":"guardian"}}}),
            "user",
            help,
        ),
        (
            "no-user",
            json!({"thread_source":"guardian_review"}),
            "assistant",
            "authentication answer",
        ),
        (
            "feature",
            json!({"source":{"subagent":{"other":"future"}},"thread_source":"agent_created_thread"}),
            "user",
            help,
        ),
        (
            "quoted-origin",
            json!({"source":"vscode"}),
            "user",
            r#"Explain {"thread_source":"guardian_review"} for authentication"#,
        ),
    ] {
        meta["id"] = json!(id);
        let header = json!({"type":"session_meta","payload":meta});
        let turn = json!({"type":"response_item","payload":{"role":role,"content":text}});
        files::write(
            logs.codex.join(format!("rollout-{id}.jsonl")),
            format!("{header}\n{turn}\n"),
        );
        ids.push(id);
    }
    assert_eq!(logs.opts(false).scan(&mut conn, true).indexed, 11);
    index_chunks(&mut conn).unwrap();
    embed_pending(&mut conn, &MockEmbedder::new()).unwrap();
    ids.sort_unstable();
    let automated = ["side", "agent-child", "old-review", "no-user"];
    let expected: Vec<_> = ids
        .iter()
        .map(|&id| {
            let label = if automated.contains(&id) {
                "automated"
            } else {
                "interactive"
            };
            (id.to_owned(), Some(label.to_owned()))
        })
        .collect();
    assert_eq!(labels(&conn), expected);
    let before = stored_session_rows(&conn, None);
    assert!(
        !before[3].is_empty(),
        "preservation check must include actual vectors"
    );
    conn.batch("UPDATE sessions SET session_type = 'interactive'");
    let path = logs.tmp.path().join("test.db");
    assert!(
        fs::metadata(path.with_extension("db-wal")).unwrap().len() > 0,
        "live WAL fixture"
    );
    for (all, count) in [(false, 0), (true, 9)] {
        let planned = preview_preserving_files(&path, all).unwrap();
        assert_eq!(planned.data["classified"], count);
        assert_eq!(planned.data["automated"], if all { 4 } else { 0 });
        assert!(!planned.degraded);
    }
    assert!(
        reclassify_sessions(&mut conn, false, false)
            .unwrap()
            .is_empty()
    );
    for repeat in [false, true] {
        let changes = conn.total_changes();
        assert_eq!(
            reclassify_sessions(&mut conn, true, false).unwrap().len(),
            9,
        );
        assert_eq!(labels(&conn), expected);
        assert_eq!(stored_session_rows(&conn, None), before);
        if repeat {
            assert_eq!(conn.total_changes(), changes);
        } else {
            conn.batch("CREATE TEMP TRIGGER reject_redundant BEFORE UPDATE ON sessions BEGIN SELECT RAISE(ABORT, 'redundant update'); END;");
        }
    }
    let query = "unmatchedvectorquery";
    assert!(
        search(&conn, query, &SearchOptions::default())
            .unwrap()
            .is_empty()
    );
    for include_automated in [false, true] {
        let options = SearchOptions {
            limit: 100,
            include_automated,
            ..Default::default()
        };
        let keyword = search(&conn, "authentication", &options).unwrap();
        let vector =
            search_with_embedder(&conn, query, &options, Some(&MockEmbedder::new())).unwrap();
        assert!(!vector.vec_degraded);
        for (results, vector_only) in [(keyword, false), (vector.results, true)] {
            let actual = results
                .into_iter()
                .map(|r| r.session.session_id)
                .sorted()
                .collect_vec();
            let wanted = ids
                .iter()
                .copied()
                .filter(|id| include_automated || !automated.contains(id))
                .filter(|id| !vector_only || *id != "no-user")
                .collect_vec();
            assert_eq!(actual, wanted);
        }
    }
}

#[test]
fn reclassification_retains_unverifiable_labels_and_falls_back_only_for_null_rows() {
    let (root, mut conn) = setup_test_db();
    for (id, source, contents, reason) in [
        ("missing", "claude", None, "missing file"),
        ("broken", "claude", Some("{broken\n"), "invalid format"),
        ("empty", "claude", Some("{}\n"), "invalid format"),
        (
            "mismatch",
            "codex",
            Some(
                r#"{"type":"session_meta","payload":{"id":"different","source":{"internal":"guardian"}}}"#,
            ),
            "session ID mismatch",
        ),
        ("wrong-source", "future", Some("{}"), "unknown source"),
    ] {
        let path = root.path().join(format!("{id}.jsonl"));
        if let Some(contents) = contents {
            fs::write(&path, contents).unwrap();
        }
        assert_eq!(origin(&path, source, id), Err(reason));
        conn.run("INSERT INTO sessions (session_id, source, file_path, session_type) VALUES (?1, ?2, ?3, 'automated')", rusqlite::params![id, source, path.to_str().unwrap()]);
        conn.seed_message(id, "user", "human question");
    }
    conn.batch("INSERT INTO sessions (session_id, source, file_path) VALUES ('null', 'claude', '/missing-source.jsonl')");
    for turn in ["<command-message>run</command-message>", "human question"] {
        conn.seed_message("null", "user", turn);
    }
    for expected_count in [1, 0] {
        let outcomes = reclassify_sessions(&mut conn, true, false).unwrap();
        assert_eq!(outcomes.len(), expected_count);
        conn.assert_strings("SELECT DISTINCT session_type FROM sessions", &["automated"]);
    }
    let path = root.path().join("broken.jsonl");
    fs::write(
        &path,
        r#"{"type":"user","message":{"content":"human question"}}"#,
    )
    .unwrap();
    reclassify_sessions(&mut conn, true, false).unwrap();
    let label: String = conn.scalar(
        "SELECT session_type FROM sessions WHERE session_id = 'broken'",
        [],
    );
    assert_eq!(label, "interactive");
}
