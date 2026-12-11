use crate::test_support::TestSql as _;
use crossbeam_utils::atomic::AtomicCell;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};

use crate::commands::{open_or_create_db, search::run_search_with, status::run_status_with};
use crate::db::embeddings;
use crate::model::tests::{FakeHost, no_recover};
use crate::output::render_text_notes;
use crate::test_support::failing_model;
use crate::test_support::{
    QueryEmbedder, bare_empty_db, command_index, permissions::temporary_mode, printed_envelope,
    search_command, seed_healthy_index, seed_orphan_vector,
};

use super::*;

#[path = "../../../tests/support/doctor_report.rs"]
mod report;
use report::{healthy_report, model_check, passing_check, report_text};

fn failed_check(name: &str, detail: &str, remedy: &str) -> Value {
    json!({ "name": name, "detail": detail, "ok": false, "remedy": remedy })
}

fn prepend_failure(report: &mut Value, index: usize, detail: &str, remedy: &str) {
    let check = &mut report["data"]["checks"][index];
    let name = check["name"].as_str().unwrap();
    let note = json!(format!("{name}: {remedy}"));
    *check = failed_check(name, detail, remedy);
    report["data"]["healthy"] = json!(false);
    report["degraded"] = json!(true);
    report["notes"].as_array_mut().unwrap().insert(0, note);
}

fn expect_orphans(report: &mut Value, chunks: bool, embeddings: bool) {
    if chunks {
        prepend_failure(
            report,
            2,
            "1 chunk(s) reference a missing session",
            "recall rebuild",
        );
    }
    if embeddings {
        prepend_failure(
            report,
            1,
            "1 embedding(s) reference a missing chunk",
            "recall doctor --fix",
        );
    }
}

fn assert_report(out: &CommandOutput, expected: &Value) {
    assert_eq!(render_text_notes(out), "");
    assert_eq!(printed_envelope(out), *expected);
    assert_eq!(out.markdown, report_text(expected));
}

impl FakeHost {
    fn broken_load() -> Self {
        Self {
            model: || anyhow::bail!("load failed"),
            ..Self::healthy()
        }
    }

    fn diagnose(
        &self,
        path: &Path,
        fix: bool,
        recover: impl FnOnce() -> Result<(), RecallError>,
    ) -> CommandOutput {
        let root = path.parent().unwrap();
        self.serve(root, |host| run_doctor(false, fix, path, host, recover))
            .unwrap()
    }
}

#[test]
fn a_fix_preserves_valid_vectors_and_reports_each_repair_it_performs() {
    use DegradedReason::{NotInstalled, ProbeFailed};
    for artifacts in [Ok(()), Err(NotInstalled), Err(ProbeFailed)] {
        for (ghost, orphan) in [(false, 0), (true, 0), (false, 1), (true, 1)] {
            let (_dir, path) = command_index(|conn| {
                seed_healthy_index(conn);
                if ghost {
                    conn.batch(
                        "INSERT INTO qa_chunks (id, session_id, content) VALUES (2, 'ghost', 'x')",
                    );
                }
            });
            let (reader, _) = db::open_db_readonly(&path).unwrap();
            let original = embeddings(&reader);
            assert!(matches!(original.as_slice(), [(1, _)]));
            if orphan == 1 {
                seed_orphan_vector(&db::open_existing_db(&path).unwrap());
            }
            let host = FakeHost {
                artifacts: AtomicCell::new(artifacts),
                ..FakeHost::healthy()
            };
            if artifacts.is_ok() {
                let mut before = healthy_report(true);
                expect_orphans(&mut before, ghost, orphan == 1);
                assert_report(&host.diagnose(&path, false, no_recover), &before);
            }
            let mut expected = healthy_report(true);
            expect_orphans(&mut expected, ghost, false);
            for (removed, recover) in [(orphan, artifacts.is_err()), (0, false)] {
                let out = host.diagnose(&path, true, || {
                    assert_eq!(
                        embeddings(&reader),
                        original,
                        "database repair must commit before model recovery"
                    );
                    host.install_if(recover)
                });
                expected["data"]["model_recovered"] = json!(recover.then_some(true));
                expected["data"]["repaired"] = json!({"orphan_embeddings": removed});
                assert_report(&out, &expected);
                assert_eq!(embeddings(&reader), original);
                reader.assert_count(
                    "qa_chunks WHERE id=2 AND session_id='ghost'",
                    i64::from(ghost),
                );
            }
        }
    }
}

#[test]
fn a_failed_repair_reports_degraded_health_and_preserves_vector_bytes_and_note_order() {
    const READ_ONLY: &str = "attempt to write a readonly database";
    for read_only in [false, true] {
        let (_dir, path) = command_index(seed_healthy_index);
        let (reader, _) = db::open_db_readonly(&path).unwrap();
        let original = embeddings(&reader);
        let _restore = read_only.then(|| temporary_mode(&path, 0o444));
        let narrow = FakeHost {
            model: || {
                Ok(Arc::new(QueryEmbedder(|_: &str| {
                    Ok(vec![0.0; EMBEDDING_DIMS - 1])
                })))
            },
            ..FakeHost::healthy()
        };
        let failed_query = FakeHost {
            model: || Ok(failing_model()),
            ..FakeHost::healthy()
        };
        for (host, installed, fault) in [
            (FakeHost::healthy(), true, None),
            (FakeHost::not_installed(), false, None),
            (
                FakeHost::broken_load(),
                true,
                Some("model not loadable: model probe failed"),
            ),
            (narrow, true, Some("embedding width 511 != expected 512")),
            (
                failed_query,
                true,
                Some("model embed failed: embedding inference failed: mock failure"),
            ),
        ] {
            let mut before = healthy_report(installed);
            if let Some(detail) = fault {
                prepend_failure(&mut before, 4, detail, "recall model download");
            }
            assert_report(&host.diagnose(&path, false, no_recover), &before);
            for (fetch, retryable) in [
                (
                    Err(RecallError::Internal("model verification refused".into())),
                    false,
                ),
                (
                    Err(RecallError::TempFailure("download interrupted".into())),
                    true,
                ),
                (Ok(()), false),
            ] {
                let mut expected = before.clone();
                let notes = expected["notes"].as_array_mut().unwrap();
                if read_only {
                    notes.push(json!(format!(
                        "fix: orphan_embeddings: repair failed: {READ_ONLY}"
                    )));
                } else {
                    seed_orphan_vector(&db::open_existing_db(&path).unwrap());
                }
                let recover = !installed || fault.is_some();
                let load_count =
                    usize::from(installed) * (1 + usize::from(recover && fetch.is_ok()));
                if recover {
                    let message = fetch
                        .as_ref()
                        .err()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| "re-fetched model still fails its probe".into());
                    notes.push(json!(format!("fix: model: recovery failed: {message}")));
                }
                let degraded = !notes.is_empty();
                expected["degraded"] = json!(degraded);
                expected["data"]["healthy"] = json!(!degraded);
                expected["data"]["repaired"] =
                    json!({"orphan_embeddings": (!read_only).then_some(1)});
                expected["data"]["model_recovered"] = json!(recover.then_some(false));
                expected["data"]["model_recovery_retryable"] = json!(recover.then_some(retryable));
                let loads = host.loads.load();
                let out = host.diagnose(&path, true, || {
                    assert!(recover, "a healthy model must not be fetched");
                    fetch
                });
                assert_eq!(host.loads.load() - loads, load_count);
                assert_eq!(embeddings(&reader), original);
                assert_report(&out, &expected);
            }
        }
    }
}

#[test]
fn null_keys_neither_hide_orphans_nor_survive_the_embedding_repair() {
    let (_dir, path) = command_index(|_| {});
    let conn = db::open_existing_db(&path).unwrap();
    conn.seed_chunk(1, "stored");
    conn.run(
        "INSERT INTO vec_chunks (rowid, embedding) VALUES (2, vec_int8(?1))",
        [vec![0u8; EMBEDDING_DIMS]],
    );
    conn.batch("INSERT INTO sessions(session_id) VALUES (NULL)");
    for (orphan_vectors, repaired) in [(true, 1), (false, 0)] {
        let mut report = healthy_report(true);
        expect_orphans(&mut report, true, orphan_vectors);
        assert_report(
            &FakeHost::healthy().diagnose(&path, false, no_recover),
            &report,
        );
        assert_eq!(fix_orphan_embeddings(&conn).unwrap(), repaired);
        conn.assert_count("vec_chunks", 0);
    }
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
fn doctor_skips_a_missing_index_and_prints_the_path_of_a_healthy_index_in_verbose_mode() {
    let db_dir = tempfile::TempDir::new().unwrap();
    let db_path = db_dir.path().join("missing.db");
    let host = FakeHost::healthy();

    let out = host.diagnose(&db_path, true, no_recover);
    assert_report(&out, &report::no_index_report());
    assert!(
        !db_path.exists(),
        "doctor must not create the database while diagnosing"
    );
    assert_eq!(host.loads.load(), 0, "a missing index loads no model");
    seed_healthy_index(&open_or_create_db(&db_path).unwrap());
    let out = host
        .serve(db_dir.path(), |host| {
            run_doctor(true, false, &db_path, host, no_recover)
        })
        .unwrap();

    let expected = healthy_report(true);
    assert_eq!(printed_envelope(&out), expected);
    let body = report_text(&expected);
    assert_eq!(out.markdown, format!("{body}DB: {}\n", db_path.display()));
}

#[test]
fn doctor_checks_unusable_schemas_without_modifying_them() {
    let empty = tempfile::tempdir().unwrap();
    let incomplete_index = |ddl| {
        command_index(|conn| {
            seed_healthy_index(conn);
            conn.batch("DROP TABLE messages_vocab");
            conn.batch(ddl);
        })
    };
    let (_partial_dir, partial) = incomplete_index("");
    let (_ranges_dir, ranges) = command_index(|conn| {
        seed_healthy_index(conn);
        conn.batch("ALTER TABLE qa_chunks ADD COLUMN vec_rowid_lo INTEGER");
    });
    let (_dir, old) = incomplete_index(
        "DROP TABLE messages;
         CREATE VIRTUAL TABLE messages USING fts5(session_id UNINDEXED, role, text, tokenize='unicode61');
         CREATE VIRTUAL TABLE messages_vocab USING fts5vocab(messages, row);"
    );
    let blank = bare_empty_db(empty.path());
    let blank_detail = format!(
        "no index: database has never been indexed; recall cannot confirm this file ({}) was created by recall — verify the path if this is unexpected",
        blank.display()
    );
    let invalid = empty.path().join("invalid.db");
    fs::write(&invalid, b"this is not a sqlite database").unwrap();
    for (path, name, (detail, remedy)) in [
        (
            invalid,
            "integrity",
            (
                "cannot open database: file is not a database",
                CORRUPT_DB_REMEDY,
            ),
        ),
        (
            blank,
            "index",
            (blank_detail.as_str(), "run `recall index`"),
        ),
        (partial, "schema", db::Refusal::Incomplete.guidance()),
        (old, "schema", db::Refusal::Unsupported.guidance()),
        (ranges, "schema", db::Refusal::VectorLayout.guidance()),
    ] {
        let original = fs::read(&path).unwrap();
        for fix in [false, true] {
            for (installed, host) in [
                (false, FakeHost::not_installed()),
                (true, FakeHost::healthy()),
            ] {
                let recover = fix && !installed;
                let out = host.diagnose(&path, fix, || host.install_if(recover));
                let mut checks = vec![failed_check(name, detail, remedy)];
                if name != "integrity" {
                    checks.push(passing_check("model_identity"));
                }
                checks.push(model_check(installed || recover));
                let mut expected = report::check_report(&checks, &[&format!("{name}: {remedy}")]);
                expected["data"]["model_recovered"] = json!(recover.then_some(true));
                assert_report(&out, &expected);
                assert!(fs::read(&path).unwrap() == original);
            }
        }
    }
}

#[test]
fn doctor_reports_an_index_with_vector_ranges_as_a_schema_failure_without_modifying_it() {
    let (detail, remedy) = db::Refusal::VectorLayout.guidance();
    for form in db::VECTOR_RANGE_FORMS {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("recall.db");
        db::seed_index_with_vector_ranges(&path, form);
        let original = fs::read(&path).unwrap();
        for fix in [false, true] {
            let out = FakeHost::healthy().diagnose(&path, fix, no_recover);
            let report = printed_envelope(&out);
            let checks = report["data"]["checks"].as_array().unwrap();
            assert_eq!(
                checks[0],
                failed_check("schema", detail, remedy),
                "{form:?}"
            );
            assert_eq!(checks[1]["name"], "model_identity", "{form:?}");
            assert_eq!(checks[1]["ok"], form == (512, None), "{form:?}");
            assert_eq!(report["data"]["repaired"], Value::Null, "{form:?}");
            assert!(fs::read(&path).unwrap() == original, "{form:?} fix={fix}");
        }
    }
}

#[test]
fn identity_failures_preserve_the_index_explain_text_only_reads_and_gate_model_recovery() {
    for (change, reason, remedy, recover) in [
        (
            "UPDATE embedding_identity SET fingerprint='other-model'",
            "index embedding identity mismatch; use a separate --db-path for this model or select the matching --model-manifest",
            "select the matching --model-manifest and index, or build this model in a separate --db-path",
            false,
        ),
        (
            "ALTER TABLE embedding_identity RENAME COLUMN fingerprint TO broken",
            "no such column: fingerprint in SELECT fingerprint FROM embedding_identity WHERE singleton=1 at offset 7",
            "build this model in a separate --db-path",
            true,
        ),
    ] {
        let (_dir, path) = command_index(|conn| {
            seed_healthy_index(conn);
            conn.seed_message("s1", "user", "healthy");
            conn.batch(change);
        });
        let status = run_status_with(false, &path, || true).unwrap();
        let search = run_search_with(search_command("healthy"), &Some(path.clone()), || {
            panic!("identity check failed but the model loader ran")
        })
        .unwrap();
        assert_eq!(search.data["results"][0]["session_id"], "s1");
        let note = format!("semantic search unavailable: {reason}; results are text-only");
        for out in [status, search] {
            let json = printed_envelope(&out);
            assert_eq!(json["degraded"], true);
            assert_eq!(json["notes"], serde_json::json!([note]));
            assert_eq!(render_text_notes(&out), format!("note: {note}\n"));
        }
        let detail = if recover {
            format!("check could not run: {reason}")
        } else {
            reason.to_owned()
        };
        let mut expected = healthy_report(recover);
        prepend_failure(&mut expected, 3, &detail, remedy);
        if recover {
            expected["data"]["model_recovered"] = json!(true);
        }
        for orphan in [false, true] {
            if orphan {
                seed_orphan_vector(&db::open_existing_db(&path).unwrap());
                expect_orphans(&mut expected, false, true);
            }
            let original = fs::read(&path).unwrap();
            let host = FakeHost::not_installed();
            let out = host.diagnose(&path, true, || host.install_if(recover));
            assert_report(&out, &expected);
            assert!(
                fs::read(&path).unwrap() == original,
                "identity and vectors must stay intact"
            );
        }
    }
}
