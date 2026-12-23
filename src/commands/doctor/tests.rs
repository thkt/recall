use super::*;
use crate::model::tests::FakeHost;
use crate::test_support::printed_envelope;
use serde_json::{Value, json};
use std::fs;

#[test]
fn missing_tables_fail_their_own_checks_and_leave_integrity_passing() {
    let conn = Connection::open_in_memory().unwrap();
    let checks = db_checks(&conn);
    assert!(matches!(checks[0], ("integrity", CheckStatus::Pass)));
    for ((name, status), expected) in checks[1..]
        .iter()
        .zip(["orphan_embeddings", "orphan_chunks"])
    {
        assert_eq!(*name, expected);
        assert!(
            matches!(status, CheckStatus::Fail(detail, CORRUPT_DB_REMEDY) if detail.starts_with("check could not run: no such table"))
        );
    }
}

#[test]
fn earlier_vector_layouts_are_untouched_by_all_commands_including_repair() {
    use crate::{Cli, dispatch};
    use clap::Parser;
    let (detail, remedy) = db::Refusal::VectorLayout.guidance();
    for form in db::VECTOR_RANGE_FORMS {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("recall.db");
        db::seed_index_with_vector_ranges(&path, form);
        let original = fs::read(&path).unwrap();
        let run = |args: &[&str]| {
            let mut cli =
                Cli::try_parse_from(["recall"].into_iter().chain(args.iter().copied())).unwrap();
            cli.db_path = Some(path.clone());
            let result = FakeHost::healthy().serve(dir.path(), |host| dispatch(cli, host));
            assert!(fs::read(&path).unwrap() == original, "{form:?} {args:?}");
            result
        };
        for args in [
            &["index"][..],
            &["rebuild"],
            &["search", db::VECTOR_RANGE_CONTENT],
            &["status"],
            &["show", "s1"],
            &["classify", "--dry-run"],
            &["classify"],
        ] {
            let error = run(args).unwrap_err();
            assert_eq!(
                error.to_string(),
                db::Refusal::VectorLayout.error().to_string(),
                "{args:?}"
            );
        }
        for args in [&["doctor"][..], &["doctor", "--fix"]] {
            let out = run(args).unwrap();
            let report = printed_envelope(&out);
            let checks = report["data"]["checks"].as_array().unwrap();
            assert_eq!(
                checks[0],
                json!({"name":"schema","ok":false,"detail":detail,"remedy":remedy}),
                "{form:?}"
            );
            assert_eq!(checks[1]["name"], "model_identity", "{form:?}");
            assert_eq!(checks[1]["ok"], form == (512, None), "{form:?}");
            assert_eq!(report["data"]["repaired"], Value::Null, "{form:?}");
        }
    }
}

#[test]
fn orphan_repair_leaves_a_missing_model_optional_even_on_a_read_only_database() {
    use crate::test_support::{command_index, permissions::temporary_mode, seed_healthy_index};
    for writable in [false, true] {
        let (dir, path) = command_index(seed_healthy_index);
        let original = db::embeddings(&db::open_db_readonly(&path).unwrap().0);
        let _guard = (!writable).then(|| temporary_mode(&path, 0o444));
        let host = FakeHost::not_installed();
        let result = host.serve(dir.path(), |model| {
            run_doctor(false, true, &path, model).unwrap()
        });
        let data = result.json();
        let model = data["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "model")
            .unwrap();
        assert_eq!(
            db::embeddings(&db::open_db_readonly(&path).unwrap().0),
            original
        );
        assert_eq!(model["ok"], true);
        assert!(
            model["detail"]
                .as_str()
                .unwrap()
                .contains(model::DOWNLOAD_COMMAND)
        );
        assert_eq!(data["healthy"], writable, "{data}");
        assert_eq!(data["repaired"]["orphan_embeddings"].is_number(), writable);
        assert!(data.get("model_recovered").is_none());
        assert!(data.get("model_recovery_retryable").is_none());
    }
}

#[test]
fn a_broken_model_does_not_hide_text_or_prevent_repairs() {
    use crate::commands::search::run_search_with;
    use crate::embedding::{Embed, EmbedError};
    use crate::test_support::{
        QueryEmbedder, TestSql as _, command_index, failing_model, search_command,
        seed_healthy_index, seed_text_vector, seed_unrecorded_vector,
    };
    use std::sync::Arc;
    let (dir, path) = command_index(|db| {
        seed_healthy_index(db);
        db.seed_message("s1", "user", "needle");
        db.seed_chunk(2, "pending");
        db.batch(
            "INSERT INTO sessions(session_id) VALUES(NULL);
                  INSERT INTO qa_chunks(id,session_id,content) VALUES(3,'missing','unowned')",
        );
    });
    let db = db::open_existing_db(&path).unwrap();
    let original = db::embeddings(&db);
    type Loader = fn() -> anyhow::Result<Arc<dyn Embed>>;
    let failures: [Loader; 3] = [
        || anyhow::bail!("failed"),
        || Ok(failing_model()),
        || Ok(Arc::new(QueryEmbedder(|_: &str| Ok(vec![0.0])))),
    ];
    for model in failures {
        let host = FakeHost {
            model,
            ..FakeHost::healthy()
        };
        seed_text_vector(&db, 9, "orphan");
        seed_unrecorded_vector(&db, 2, "previous owner");
        assert!(
            matches!(db_checks(&db)[1].1, CheckStatus::Fail(ref detail, _) if detail.starts_with("2 "))
        );
        host.serve(dir.path(), |model| {
            let out = run_search_with(search_command("needle"), &Some(path.clone()), || {
                model.load_cached()
            })
            .unwrap();
            assert_eq!(out.json()["results"][0]["session_id"], "s1");
            assert!(out.degraded);
            let repair = run_doctor(true, true, &path, model).unwrap();
            assert_eq!(repair.json()["checks"][2]["ok"], false);
            let checks = repair.json()["checks"].as_array().unwrap();
            let failed = checks.iter().find(|c| c["name"] == "model").unwrap();
            assert_eq!(failed["ok"], false);
            assert_eq!(failed["remedy"], model::DOWNLOAD_COMMAND);
            assert_eq!(repair.json()["repaired"]["orphan_embeddings"], 2);
            assert_eq!(db::embeddings(&db), original);
        });
    }
    let out = run_search_with(search_command("needle"), &Some(path), || {
        Ok(Arc::new(QueryEmbedder(|_: &str| Err(EmbedError::NoTokens))))
    })
    .unwrap();
    assert_eq!(out.json()["results"][0]["session_id"], "s1");
    assert!(!out.degraded);
}

#[test]
fn message_coverage_reports_unsafe_ranges_and_missing_sessions_without_writing() {
    use crate::test_support::TestSql as _;
    let (_dir, conn) = db::setup_test_db();
    conn.seed_session("a");
    conn.seed_session("b");
    conn.seed_session("empty");
    conn.seed_message("a", "user", "question");
    conn.seed_message("b", "user", "other");
    conn.seed_message("a", "assistant", "correction");
    conn.set_message_range("a", Some(1), Some(3));
    conn.set_message_range("b", Some(2), Some(2));
    let check = |ok| {
        conn.batch("PRAGMA query_only=ON");
        let checks = db_checks(&conn);
        conn.batch("PRAGMA query_only=OFF");
        let status = &checks.iter().find(|c| c.0 == "message_coverage").unwrap().1;
        if ok {
            assert!(matches!(status, CheckStatus::Pass));
        } else {
            assert!(matches!(status, CheckStatus::Fail(detail, remedy)
                if !detail.contains("could not run") && remedy.contains("--db-path")));
        }
    };
    check(true);
    for (lo, hi) in [(1, 2), (2, 3), (1, 0)] {
        conn.set_message_range("a", Some(lo), Some(hi));
        check(false);
    }
    conn.batch(
        "UPDATE sessions SET message_rowid_lo='bad', message_rowid_hi=3 WHERE session_id='a'",
    );
    check(false);
    conn.set_message_range("a", Some(1), None);
    check(true);
    conn.batch("DELETE FROM sessions WHERE session_id='a'");
    check(false);
}
