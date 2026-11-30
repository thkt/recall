use std::fs;
use std::sync::Arc;

use serde_json::{Value, json};

use crate::commands::search::run_search_in;
use crate::embedder;
use crate::embedding::{ChunkedEmbedding, Embed, EmbedError, EmbedOptions};
use crate::model::tests::{CachedArtifacts, FakeHost, SharedCell};
use crate::output::render_text_notes;
use crate::test_support::{
    bare_empty_db, command_index, printed_envelope, search_command, seed_healthy_index,
};

use super::*;

fn passing_check(name: &str) -> Value {
    json!({ "name": name, "detail": null, "ok": true, "remedy": null })
}

fn failed_check(name: &str, detail: &str, remedy: &str) -> Value {
    json!({ "name": name, "detail": detail, "ok": false, "remedy": remedy })
}

fn healthy_report() -> Value {
    json!({
        "data": {
            "checks": (["integrity", "orphan_embeddings", "orphan_chunks", "model_identity", "model"].map(passing_check)),
            "healthy": true,
            "model_recovered": null,
            "model_recovery_retryable": null,
            "repaired": null,
        },
        "degraded": false,
        "notes": [],
    })
}

fn assert_report(out: &CommandOutput, header: &str, expected: &Value) {
    assert_eq!(printed_envelope(out), *expected);
    assert_eq!(out.markdown.split_once("  ").unwrap().0, header);
}

fn unhealthy_report(notes: &[&str]) -> Value {
    let mut expected = healthy_report();
    expected["data"]["healthy"] = json!(false);
    expected["degraded"] = json!(true);
    expected["notes"] = json!(notes);
    expected
}

impl FakeHost {
    fn diagnose(
        &self,
        path: &Path,
        fix: bool,
        recover: impl FnOnce() -> Result<(), RecallError>,
    ) -> CommandOutput {
        let root = path.parent().unwrap();
        self.serve(root, &root.join("probe"), |host| {
            run_doctor_in(false, fix, &Some(path.to_path_buf()), host, recover)
        })
        .unwrap()
    }
}

fn no_recover() -> Result<(), RecallError> {
    panic!("model recovery must not run")
}

struct WidthEmbedder(usize);

impl Embed for WidthEmbedder {
    fn embed_query(&self, _text: &str) -> Result<Vec<f32>, EmbedError> {
        Ok(vec![0.0; self.0])
    }
    fn embed_document(&self, _text: &str) -> Result<ChunkedEmbedding, EmbedError> {
        unreachable!("doctor probe only calls embed_query")
    }
    fn embed_documents_batch(
        &self,
        _texts: &[&str],
        _options: &EmbedOptions,
    ) -> Result<Vec<ChunkedEmbedding>, EmbedError> {
        unreachable!("doctor probe only calls embed_query")
    }
}

#[test]
fn doctor_reports_both_orphans_but_repairs_only_embeddings() {
    let (_dir, path) = command_index(|conn| {
        seed_healthy_index(conn);
        let vector = embedder::MockEmbedder::deterministic_vector("orphan");
        db::seed_chunk_vector(conn, 999, 0, &vector);
        conn.execute(
            "INSERT INTO qa_chunks (id, session_id, content) VALUES (2, 'ghost', 'x')",
            [],
        )
        .unwrap();
    });
    let host = FakeHost::healthy();
    let before = host.diagnose(&path, false, no_recover);
    assert_eq!(render_text_notes(&before), "");
    assert_eq!(
        before.markdown,
        concat!(
            "Health: degraded\n  integrity [ok]\n",
            "  orphan_embeddings [FAIL] 1 embedding(s) reference a missing chunk -> recall doctor --fix\n",
            "  orphan_chunks [FAIL] 1 chunk(s) reference a missing session -> recall rebuild\n",
            "  model_identity [ok]\n  model [ok]\n",
        )
    );
    let mut expected = unhealthy_report(&[
        "orphan_embeddings: recall doctor --fix",
        "orphan_chunks: recall rebuild",
    ]);
    expected["data"]["checks"][1] = failed_check(
        "orphan_embeddings",
        "1 embedding(s) reference a missing chunk",
        "recall doctor --fix",
    );
    expected["data"]["checks"][2] = failed_check(
        "orphan_chunks",
        "1 chunk(s) reference a missing session",
        "recall rebuild",
    );
    assert_eq!(printed_envelope(&before), expected);

    expected["data"]["checks"][1] = passing_check("orphan_embeddings");
    expected["notes"] = json!(["orphan_chunks: recall rebuild"]);
    for repaired in [1, 0] {
        let out = host.diagnose(&path, true, no_recover);
        expected["data"]["repaired"] = json!({"orphan_embeddings": repaired});
        assert_report(
            &out,
            &format!("Health: degraded\nRepaired orphan_embeddings: {repaired} row(s)\n"),
            &expected,
        );
    }
    assert_eq!(
        stored_rows(&path, "SELECT chunk_id, sub_idx FROM vec_chunks", |r| Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, i64>(1)?
        ))),
        [(1, 0)]
    );
    assert_eq!(
        stored_rows(&path, "SELECT session_id FROM qa_chunks WHERE id=2", |r| {
            r.get::<_, String>(0)
        }),
        ["ghost"]
    );
}

#[test]
fn repairing_the_only_failing_check_restores_health() {
    let (_dir, path) = command_index(|conn| {
        seed_healthy_index(conn);
        db::seed_chunk_vector(
            conn,
            999,
            0,
            &embedder::MockEmbedder::deterministic_vector("orphan"),
        );
    });
    let out = FakeHost::healthy().diagnose(&path, true, no_recover);
    let mut expected = healthy_report();
    expected["data"]["repaired"] = json!({"orphan_embeddings": 1});
    assert_report(
        &out,
        "Health: healthy\nRepaired orphan_embeddings: 1 row(s)\n",
        &expected,
    );
}

#[test]
fn doctor_reports_model_probe_failures() {
    let (_dir, path) = command_index(seed_healthy_index);
    for (host, detail) in [
        (
            FakeHost {
                probe_result: || anyhow::bail!("probe failed"),
                ..FakeHost::healthy()
            },
            "model not loadable: model probe failed",
        ),
        (
            FakeHost {
                model: || Ok(Arc::new(WidthEmbedder(EMBEDDING_DIMS - 1))),
                ..FakeHost::healthy()
            },
            "embedding width 767 != expected 768",
        ),
        (
            FakeHost {
                model: || Ok(Arc::new(embedder::MockEmbedder::failing_after(0))),
                ..FakeHost::healthy()
            },
            "model embed failed: embedding inference failed: mock failure",
        ),
    ] {
        let out = host.diagnose(&path, false, no_recover);
        assert_eq!(
            out.data["checks"][4],
            failed_check("model", detail, "recall model download")
        );
        assert!(out.degraded);
    }
}

#[test]
fn doctor_recovers_missing_and_corrupt_models() {
    let (_dir, path) = command_index(seed_healthy_index);
    for host in [
        FakeHost::not_installed(),
        FakeHost {
            artifacts: SharedCell::new(CachedArtifacts::Corrupt),
            ..FakeHost::healthy()
        },
    ] {
        let out = host.diagnose(&path, true, || {
            host.install();
            Ok(())
        });
        let mut expected = healthy_report();
        expected["data"]["model_recovered"] = json!(true);
        expected["data"]["repaired"] = json!({"orphan_embeddings": 0});
        assert_report(
            &out,
            "Health: healthy\nRepaired orphan_embeddings: 0 row(s)\nRecovered model\n",
            &expected,
        );
    }
}

#[test]
fn recovery_errors_keep_probe_health_and_report_retryability() {
    let broken_probe = || FakeHost {
        probe_result: || anyhow::bail!("probe failed"),
        ..FakeHost::healthy()
    };
    let (_dir, path) = command_index(seed_healthy_index);
    for (host, result, message, healthy, retryable, probes) in [
        (
            FakeHost::not_installed(),
            Err(RecallError::Internal("GPU backend unavailable".into())),
            "GPU backend unavailable",
            true,
            false,
            0,
        ),
        (
            broken_probe(),
            Err(RecallError::TempFailure("download interrupted".into())),
            "download interrupted",
            false,
            true,
            1,
        ),
        (
            broken_probe(),
            Ok(()),
            "re-fetched model still fails its probe",
            false,
            false,
            2,
        ),
    ] {
        let out = host.diagnose(&path, true, || result);
        assert_eq!(host.probes.get(), probes);
        assert_eq!(out.data["healthy"], healthy);
        assert!(out.degraded);
        assert_eq!(out.data["model_recovered"], false);
        assert_eq!(out.data["model_recovery_retryable"], retryable);
        let mut notes = Vec::new();
        if !healthy {
            notes.push("model: recall model download".to_owned());
        }
        notes.push(format!("fix: model: recovery failed: {message}"));
        assert_eq!(printed_envelope(&out)["notes"], json!(notes));
        assert!(
            out.markdown
                .contains(&format!("Model recovery failed: {message}\n"))
        );
    }
}

#[test]
fn doctor_reports_unhealthy_and_does_not_create_db_when_absent() {
    let db_dir = tempfile::TempDir::new().unwrap();
    let db_path = db_dir.path().join("missing.db");
    let host = FakeHost::healthy();

    host.diagnose(&db_path, true, no_recover);
    assert!(
        !db_path.exists(),
        "doctor must not create the database while diagnosing"
    );
    assert_eq!(host.probes.get(), 0, "a missing index loads no model");
}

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
fn verbose_doctor_of_a_healthy_index_prints_the_database_path() {
    let (db_dir, db_path) = command_index(seed_healthy_index);

    let out = FakeHost::healthy()
        .serve(db_dir.path(), &db_dir.path().join("probe"), |host| {
            run_doctor_in(true, false, &Some(db_path.clone()), host, no_recover)
        })
        .unwrap();

    assert_eq!(
        out.markdown,
        format!(
            concat!(
                "Health: healthy\n",
                "  integrity [ok]\n",
                "  orphan_embeddings [ok]\n",
                "  orphan_chunks [ok]\n",
                "  model_identity [ok]\n",
                "  model [ok]\n",
                "DB: {}\n",
            ),
            db_path.display()
        )
    );
    assert_eq!(printed_envelope(&out), healthy_report());
}

#[test]
fn doctor_checks_unusable_schemas_without_modifying_them() {
    let empty = tempfile::tempdir().unwrap();
    let (_partial_dir, partial) = command_index(|conn| {
        seed_healthy_index(conn);
        conn.execute_batch("DROP TABLE messages_vocab").unwrap();
    });
    let (_dir, old) = command_index(|conn| {
        seed_healthy_index(conn);
        conn.execute_batch(
            "DROP TABLE messages_vocab;
             DROP TABLE messages;
             CREATE VIRTUAL TABLE messages USING fts5(session_id UNINDEXED, role, text, tokenize='unicode61');
             CREATE VIRTUAL TABLE messages_vocab USING fts5vocab(messages, row);"
        ).unwrap();
    });
    let blank = bare_empty_db(empty.path());
    let blank_detail = format!(
        "no index: database has never been indexed; recall cannot confirm this file ({}) was created by recall — verify the path if this is unexpected",
        blank.display()
    );
    for (path, name, (detail, remedy)) in [
        (
            blank,
            "index",
            (blank_detail.as_str(), "run `recall index`"),
        ),
        (partial, "schema", db::Refusal::Incomplete.guidance()),
        (old, "schema", db::Refusal::Unsupported.guidance()),
    ] {
        let original = fs::read(&path).unwrap();
        for fix in [false, true] {
            let out = FakeHost::healthy().diagnose(&path, fix, no_recover);
            assert_eq!(
                out.data["checks"],
                json!([
                    failed_check(name, detail, remedy),
                    passing_check("model_identity"),
                    passing_check("model")
                ])
            );
            assert!(out.degraded);
            assert!(out.data["repaired"].is_null());
            assert!(fs::read(&path).unwrap() == original);
        }
    }
}

#[test]
fn doctor_still_starts_the_probe_after_search_has_recorded_the_environment() {
    let (db_dir, db_path) = command_index(seed_healthy_index);
    let records_dir = db_dir.path().join("probe");
    let host = FakeHost::healthy();
    for _ in 0..2 {
        let search = host
            .serve(db_dir.path(), &records_dir, |host| {
                run_search_in(
                    search_command("healthy chunk"),
                    &Some(db_path.clone()),
                    host,
                )
            })
            .unwrap();
        assert!(!search.degraded);
    }
    assert_eq!(host.probes.get(), 1, "the second search skipped the probe");

    let out = host.diagnose(&db_path, false, no_recover);
    assert!(!out.degraded);
    assert_eq!(host.probes.get(), 2, "doctor runs the probe every time");
}

fn stored_rows<T>(
    db_path: &Path,
    sql: &str,
    row: impl FnMut(&rusqlite::Row<'_>) -> rusqlite::Result<T>,
) -> Vec<T> {
    let (conn, _) = db::open_db_readonly(db_path).unwrap();
    let mut stmt = conn.prepare(sql).unwrap();
    stmt.query_map([], row)
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

#[test]
fn doctor_fix_of_an_index_built_for_another_model_reports_the_mismatch_once_and_changes_neither_its_identity_nor_the_model()
 {
    let (_dir, db_path) = command_index(|conn| {
        seed_healthy_index(conn);
        conn.execute(
            "UPDATE embedding_identity SET fingerprint = 'other-model'",
            [],
        )
        .unwrap();
    });
    let host = FakeHost::not_installed();

    let out = host.diagnose(&db_path, true, no_recover);

    let mut expected = unhealthy_report(&[
        "model_identity: select the matching --model-manifest and index, or build this model in a separate --db-path",
    ]);
    expected["data"]["checks"][3] = failed_check(
        "model_identity",
        "index embedding identity mismatch; use a separate --db-path for this model or select the matching --model-manifest",
        "select the matching --model-manifest and index, or build this model in a separate --db-path",
    );
    expected["data"]["checks"][4]["detail"] = json!("model not installed; search runs FTS-only");
    assert_report(&out, "Health: degraded\n", &expected);
    assert_eq!(
        stored_rows(
            &db_path,
            "SELECT fingerprint FROM embedding_identity",
            |r| r.get::<_, String>(0)
        ),
        vec!["other-model".to_owned()]
    );
}

#[test]
fn doctor_fix_that_cannot_write_the_index_is_degraded_and_says_why() {
    use std::os::unix::fs::PermissionsExt;

    let (_db_dir, db_path) = command_index(seed_healthy_index);
    fs::set_permissions(&db_path, fs::Permissions::from_mode(0o444)).unwrap();

    let out = FakeHost::healthy().diagnose(&db_path, true, no_recover);

    assert_eq!(
        render_text_notes(&out),
        "",
        "the report already shows its note, so a text run adds no stderr line for it"
    );
    let mut expected = healthy_report();
    expected["data"]["repaired"] = json!({"orphan_embeddings": null});
    expected["degraded"] = json!(true);
    expected["notes"] =
        json!(["fix: orphan_embeddings: repair failed: attempt to write a readonly database"]);
    assert_report(
        &out,
        "Health: healthy\nRepair failed orphan_embeddings: attempt to write a readonly database\n",
        &expected,
    );
}

#[test]
fn doctor_fix_of_an_index_whose_model_identity_cannot_be_read_reports_it_and_still_installs_a_missing_model()
 {
    let (_dir, db_path) = command_index(|conn| {
        seed_healthy_index(conn);
        conn.execute_batch(
            "DROP TABLE embedding_identity;
         CREATE TABLE embedding_identity (singleton INTEGER PRIMARY KEY, manifest TEXT);",
        )
        .unwrap();
    });
    let host = FakeHost::not_installed();

    let out = host.diagnose(&db_path, true, || {
        host.install();
        Ok(())
    });

    let mut expected =
        unhealthy_report(&["model_identity: build this model in a separate --db-path"]);
    expected["data"]["checks"][3] = failed_check(
        "model_identity",
        "check could not run: no such column: fingerprint in SELECT fingerprint FROM embedding_identity WHERE singleton=1 at offset 7",
        "build this model in a separate --db-path",
    );
    expected["data"]["model_recovered"] = json!(true);
    assert_report(&out, "Health: degraded\nRecovered model\n", &expected);
}

#[test]
fn doctor_reports_invalid_database_and_can_still_recover_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recall.db");
    let invalid = b"this is not a sqlite database";
    fs::write(&path, invalid).unwrap();
    for fix in [false, true] {
        let host = FakeHost::not_installed();
        let out = host.diagnose(&path, fix, || {
            assert!(fix);
            host.install();
            Ok(())
        });
        assert_eq!(
            out.data["checks"][0],
            failed_check(
                "integrity",
                "cannot open database: file is not a database",
                CORRUPT_DB_REMEDY
            )
        );
        assert_eq!(out.data["checks"].as_array().unwrap().len(), 2);
        assert_eq!(out.data["checks"][1]["name"], "model");
        assert_eq!(out.data["model_recovered"], json!(fix.then_some(true)));
        assert!(out.degraded);
        assert_eq!(fs::read(&path).unwrap(), invalid);
    }
}
