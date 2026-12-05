use crate::test_support::{TestSql as _, append_log, rewrite_with_mtime};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;
use std::time::Duration;
use std::{fs, mem};

use rusqlite::Connection;

use super::tests::labels;
use super::{ClassifyPhase, reclassify_sessions, reclassify_sessions_observed};
use crate::db::{open_db, setup_test_db};
use crate::error::{RecallError, error_envelope};

fn fixture() -> (tempfile::TempDir, Connection, Connection) {
    let (root, conn) = setup_test_db();
    for id in ["a", "b"] {
        let log = root.path().join(format!("{id}.jsonl"));
        fs::write(
            &log,
            r#"{"type":"user","message":{"content":"question"},"isSidechain":true}"#,
        )
        .unwrap();
        conn.run(
            "INSERT INTO sessions (session_id, source, file_path) VALUES (?1, 'claude', ?2)",
            [id, log.to_str().unwrap()],
        );
    }
    let other = open_db(&root.path().join("test.db")).unwrap();
    other.busy_timeout(Duration::ZERO).unwrap();
    (root, conn, other)
}

fn apply_observed(
    conn: &mut Connection,
    observe: impl FnMut(ClassifyPhase),
) -> anyhow::Result<Vec<super::ClassifyOutcome>> {
    reclassify_sessions_observed(conn, true, false, observe)
}

fn assert_retryable(error: &anyhow::Error) {
    assert!(matches!(error.downcast_ref(),
        Some(RecallError::TempFailure(message)) if message.contains("no classification changes")));
}

#[test]
fn database_commits_invalidate_the_whole_attempt_even_when_values_return_to_the_snapshot() {
    for change in [
        "UPDATE sessions SET session_type = CASE WHEN session_type IS NULL THEN 'interactive' ELSE NULL END WHERE session_id = 'a'",
        "UPDATE sessions SET file_path = file_path || 'x', source = 'codex' WHERE session_id = 'a'",
        "INSERT INTO messages(session_id,role,text) VALUES ('a','user','changed')",
        "INSERT INTO sessions(session_id) SELECT 'new-' || COUNT(*) FROM sessions",
        "INSERT OR REPLACE INTO sessions(session_id) VALUES ('a'); DELETE FROM sessions WHERE session_id = 'a'",
        "DELETE FROM sessions WHERE session_id = 'a'; INSERT INTO sessions(session_id) VALUES ('a')",
        "UPDATE sessions SET session_type = 'interactive' WHERE session_id = 'a';
         UPDATE sessions SET session_type = NULL WHERE session_id = 'a';",
        "UPDATE unrelated SET value = value + 1;",
    ] {
        let (_root, mut conn, other) = fixture();
        other.batch("CREATE TABLE unrelated(value); INSERT INTO unrelated VALUES (0)");
        let mut committed = labels(&conn);
        let mut attempts = 0;
        let result = apply_observed(&mut conn, |phase| {
            if matches!(phase, ClassifyPhase::Prepared) {
                attempts += 1;
                other.batch(change);
                committed = labels(&other);
            }
        });
        assert_retryable(&result.err().expect("every attempt must conflict"));
        assert_eq!(attempts, 3);
        assert_eq!(labels(&conn), committed);
        assert!(
            committed
                .iter()
                .any(|(id, label)| id == "b" && label.is_none())
        );
    }
}

#[test]
fn the_snapshot_fails_before_reading_files_and_only_missing_schema_in_preview_suggests_rebuild() {
    let (_root, mut conn, _other) = fixture();
    conn.batch("INSERT INTO messages VALUES ('b','user',X'FF')");
    for dry_run in [false, true] {
        let error = reclassify_sessions_observed(&mut conn, true, dry_run, |_| {
            panic!("snapshot must decode every row first")
        })
        .err()
        .unwrap();
        assert!(
            matches!(error.downcast_ref(), Some(rusqlite::Error::InvalidColumnType(4, name, _)) if name == "text")
        );
    }
    conn.batch("DROP TABLE messages");

    for dry_run in [false, true] {
        let error = reclassify_sessions(&mut conn, true, dry_run)
            .err()
            .expect("the snapshot query must fail")
            .to_string();
        assert!(error.contains("no such table"), "{error}");
        for guidance in ["classify --dry-run", "recall rebuild"] {
            assert_eq!(error.contains(guidance), dry_run, "{error}");
        }
    }
}

#[test]
fn classification_retries_an_empty_snapshot_then_a_first_turn_changed_during_read() {
    let (root, mut conn, other) = fixture();
    conn.batch("DELETE FROM sessions");
    let log = root.path().join("new.jsonl");
    fs::write(
        &log,
        r#"{"type":"user","message":{"content":"human question"}}"#,
    )
    .unwrap();
    let mut snapshots = 0;
    let mut reads = 0;
    let outcomes = reclassify_sessions_observed(&mut conn, false, false,
        |phase| match phase {
            ClassifyPhase::BeforeRead => {
                reads += 1;
                if reads == 1 {
                    other.run("UPDATE messages SET text = ?1 WHERE session_id = 'new'", [format!("{}<command-message>run", " ".repeat(120))]);
                }
            }
            ClassifyPhase::Snapshot => {
                snapshots += 1;
                if snapshots == 1 {
                    other.run("INSERT INTO sessions(session_id, source, file_path) VALUES ('new', 'claude', ?1), ('missing', 'claude', '/missing')", [log.to_str().unwrap()]);
                    other.run("INSERT INTO messages(session_id, role, text) VALUES ('new', 'user', 'human question'), ('missing', 'user', ?1)", ["\x1b[31m<command-message>run"]);
                }
            }
            _ => {}
        }).unwrap();
    assert_eq!((snapshots, reads, outcomes.len()), (3, 2, 2));
    assert_eq!(
        labels(&conn),
        [
            ("missing".to_owned(), Some("interactive".to_owned())),
            ("new".to_owned(), Some("automated".to_owned())),
        ]
    );
}

#[test]
fn classification_retries_only_observable_file_changes() {
    let mutations = [
        "append",
        "replace",
        "delete",
        "recover",
        "permissions",
        "same_stamp",
    ];
    for (boundary, cases) in [
        ("before_read", &["replace", "delete"][..]),
        ("after_read", mutations.as_slice()),
        ("before_apply", mutations.as_slice()),
    ] {
        for &mutation in cases {
            let (root, mut conn, _other) = fixture();
            let log = root.path().join("a.jsonl");
            if mutation == "recover" {
                fs::remove_file(&log).unwrap();
            }
            let mut changed = false;
            let mut retries = 0;
            let mut mutate_once = || {
                if mem::replace(&mut changed, true) {
                    return;
                }
                match mutation {
                    "append" => append_log(
                        &log,
                        "\n{\"type\":\"user\",\"sessionId\":\"another-session\"}\n",
                    ),
                    "replace" | "recover" => {
                        let replacement = root.path().join("replacement");
                        fs::write(
                            &replacement,
                            "{\"type\":\"user\",\"message\":{\"content\":\"now interactive\"}}\n",
                        )
                        .unwrap();
                        fs::rename(replacement, &log).unwrap();
                    }
                    "same_stamp" => {
                        let original = fs::read_to_string(&log).unwrap();
                        let changed = original.replace(":true", ":null");
                        assert_ne!(original, changed);
                        assert_eq!(original.len(), changed.len());
                        let mtime = fs::metadata(&log).unwrap().modified().unwrap();
                        rewrite_with_mtime(&log, changed, mtime);
                    }
                    "delete" => fs::remove_file(&log).unwrap(),
                    "permissions" => {
                        let mut permissions = fs::metadata(&log).unwrap().permissions();
                        permissions.set_readonly(true);
                        fs::set_permissions(&log, permissions).unwrap();
                    }
                    _ => unreachable!(),
                }
            };
            let outcomes = apply_observed(&mut conn, |phase| match phase {
                ClassifyPhase::BeforeRead if boundary == "before_read" => mutate_once(),
                ClassifyPhase::AfterRead("a", origin)
                    if boundary == "before_read" && retries == 0 =>
                {
                    assert_eq!(origin, Ok(true));
                }
                ClassifyPhase::AfterRead(..) if boundary == "after_read" => mutate_once(),
                ClassifyPhase::Prepared if boundary == "before_apply" => mutate_once(),
                ClassifyPhase::Retry => retries += 1,
                _ => {}
            })
            .unwrap();
            assert_eq!(
                retries,
                usize::from(mutation != "same_stamp"),
                "{boundary}/{mutation}"
            );
            assert_eq!(outcomes.len(), 2);
            let expected = if matches!(mutation, "permissions" | "same_stamp") {
                "automated"
            } else {
                "interactive"
            };
            assert_eq!(
                labels(&conn)[0].1.as_deref(),
                Some(expected),
                "{boundary}/{mutation}"
            );
            if mutation == "same_stamp" {
                reclassify_sessions(&mut conn, true, false).unwrap();
                assert_eq!(labels(&conn)[0].1.as_deref(), Some("interactive"));
            }
        }
    }
}

#[test]
fn classification_retries_apply_conflicts_and_preview_can_finish_under_a_writer() {
    #[derive(Clone, Copy)]
    enum Conflict {
        Append,
        HeldWriter,
        RewriteDuringReadWithWriter,
        ReleaseOnRetry(usize),
    }
    use Conflict::*;
    for (conflict, preview, retries) in [
        (Append, false, 3),
        (Append, true, 0),
        (HeldWriter, false, 3),
        (HeldWriter, true, 0),
        (RewriteDuringReadWithWriter, true, 1),
        (ReleaseOnRetry(1), false, 1),
        (ReleaseOnRetry(2), false, 2),
        (ReleaseOnRetry(3), false, 3),
    ] {
        let (root, mut conn, other) = fixture();
        conn.busy_timeout(Duration::ZERO).unwrap();
        if !matches!(conflict, Append) {
            other.batch("BEGIN IMMEDIATE");
        }
        let before = labels(&conn);
        let mut retry_count = 0;
        let mut rewrite = matches!(conflict, RewriteDuringReadWithWriter);
        let result = reclassify_sessions_observed(&mut conn, true, preview, |phase| match phase {
            ClassifyPhase::AfterRead(..) if mem::take(&mut rewrite) => {
                fs::write(root.path().join("a.jsonl"), "{}").unwrap();
            }
            ClassifyPhase::Prepared if matches!(conflict, Append) => {
                append_log(&root.path().join("a.jsonl"), "\n")
            }
            ClassifyPhase::Retry => {
                retry_count += 1;
                if matches!(conflict, ReleaseOnRetry(n) if n == retry_count) {
                    other.batch("ROLLBACK");
                }
            }
            _ => {}
        });
        assert_eq!(retry_count, retries);
        if retries < 3 {
            let outcomes = result.unwrap();
            let first = if matches!(conflict, RewriteDuringReadWithWriter) {
                "interactive"
            } else {
                "automated"
            };
            let actual: Vec<_> = outcomes
                .iter()
                .map(|o| (o.session_id.as_str(), super::session_label(o.automated)))
                .collect();
            assert_eq!(actual, [("a", first), ("b", "automated")]);
        } else {
            assert_retryable(&result.err().unwrap());
        }
        if retries < 3 && !preview {
            assert_eq!(
                labels(&conn),
                ["a", "b"].map(|id| (id.into(), Some("automated".into())))
            );
        } else {
            assert_eq!(labels(&conn), before);
        }
    }
}

#[test]
fn failed_or_interrupted_apply_rolls_back_earlier_classification_updates() {
    for interrupt in [false, true] {
        let (_root, mut conn, _other) = fixture();
        let before = labels(&conn);
        if interrupt {
            let interrupted = catch_unwind(AssertUnwindSafe(|| {
                apply_observed(&mut conn, |phase| {
                    if matches!(phase, ClassifyPhase::Updated) {
                        panic!("interrupt after the first update");
                    }
                })
                .unwrap();
            }));
            assert!(interrupted.is_err());
        } else {
            conn.batch("CREATE TEMP TRIGGER reject_second BEFORE UPDATE ON sessions WHEN NEW.session_id = 'b' BEGIN SELECT RAISE(ABORT, 'synthetic apply failure'); END;");
            let error = reclassify_sessions(&mut conn, true, false).err().unwrap();
            assert!(error.to_string().contains("synthetic apply failure"));
            assert_ne!(
                error_envelope(&error).exit_code(),
                ExitCode::from(75),
                "SQL failures are not input conflicts"
            );
        }
        assert_eq!(labels(&conn), before);
    }
}
