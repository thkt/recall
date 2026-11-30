use std::cell::{Cell, RefCell};
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;
use std::time::Duration;

use rusqlite::Connection;

use super::{
    ClassifyPhase, read_classification_origin, reclassify_sessions, reclassify_sessions_observed,
};
use crate::db::open_db;
use crate::error::{RecallError, error_envelope};

fn fixture() -> (tempfile::TempDir, Connection, Connection) {
    let root = tempfile::tempdir().unwrap();
    let db = root.path().join("index.db");
    let conn = open_db(&db).unwrap();
    for id in ["a", "b"] {
        let log = root.path().join(format!("{id}.jsonl"));
        fs::write(
            &log,
            r#"{"type":"user","message":{"content":"question"},"isSidechain":true}"#,
        )
        .unwrap();
        conn.execute(
            "INSERT INTO sessions (session_id, source, file_path) VALUES (?1, 'claude', ?2)",
            [id, log.to_str().unwrap()],
        )
        .unwrap();
    }
    let other = open_db(&db).unwrap();
    other.busy_timeout(Duration::ZERO).unwrap();
    (root, conn, other)
}

fn labels(conn: &Connection) -> Vec<(String, Option<String>)> {
    conn.prepare("SELECT session_id, session_type FROM sessions ORDER BY session_id")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect()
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
        other
            .execute_batch("CREATE TABLE unrelated(value); INSERT INTO unrelated VALUES (0)")
            .unwrap();
        let mut committed = labels(&conn);
        let mut attempts = 0;
        let result = reclassify_sessions_observed(
            &mut conn,
            true,
            false,
            read_classification_origin,
            |phase| {
                if matches!(phase, ClassifyPhase::Prepared) {
                    attempts += 1;
                    other.execute_batch(change).unwrap();
                    committed = labels(&other);
                }
            },
        );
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
fn preview_retries_an_unstable_read_and_completes_while_another_writer_holds_the_lock() {
    let (root, mut conn, other) = fixture();
    conn.busy_timeout(Duration::ZERO).unwrap();
    other.execute_batch("BEGIN IMMEDIATE").unwrap();
    let mut reads = 0;
    let mut retries = 0;
    let outcomes = reclassify_sessions_observed(
        &mut conn,
        true,
        true,
        |file, path, source, id| {
            let origin = read_classification_origin(file, path, source, id);
            reads += 1;
            if reads == 1 {
                fs::write(root.path().join("a.jsonl"), "{}").unwrap();
            }
            origin
        },
        |phase| {
            if matches!(phase, ClassifyPhase::Retry) {
                retries += 1;
            }
        },
    )
    .unwrap();
    assert_eq!(retries, 1);
    assert_eq!(outcomes.len(), 2);
    assert!(labels(&conn).iter().all(|(_, label)| label.is_none()));
}

#[test]
fn a_released_writer_allows_the_next_attempt_to_commit() {
    let (_root, mut conn, other) = fixture();
    conn.busy_timeout(Duration::ZERO).unwrap();
    other.execute_batch("BEGIN IMMEDIATE").unwrap();
    let mut retries = 0;
    reclassify_sessions_observed(
        &mut conn,
        true,
        false,
        read_classification_origin,
        |phase| {
            if matches!(phase, ClassifyPhase::Retry) {
                retries += 1;
                other.execute_batch("ROLLBACK").unwrap();
            }
        },
    )
    .unwrap();
    assert_eq!(retries, 1);
    assert!(
        labels(&conn)
            .iter()
            .all(|(_, label)| label.as_deref() == Some("automated"))
    );
}

#[test]
fn a_missing_messages_table_adds_rebuild_guidance_only_for_dry_run() {
    let (_root, mut conn, _other) = fixture();
    conn.execute_batch("DROP TABLE messages").unwrap();

    let dry_run = reclassify_sessions(&mut conn, true, true)
        .err()
        .expect("the snapshot query must fail");
    let apply = reclassify_sessions(&mut conn, true, false)
        .err()
        .expect("the snapshot query must fail");

    let dry_run = dry_run.to_string();
    assert!(dry_run.contains("classify --dry-run"), "{dry_run}");
    assert!(dry_run.contains("recall rebuild"), "{dry_run}");
    let apply = apply.to_string();
    assert!(apply.contains("no such table"), "{apply}");
    assert!(!apply.contains("recall rebuild"), "{apply}");
}

#[test]
fn classification_retries_an_empty_snapshot_then_a_first_turn_changed_during_read() {
    let (root, mut conn, other) = fixture();
    conn.execute("DELETE FROM sessions", []).unwrap();
    let log = root.path().join("new.jsonl");
    fs::write(
        &log,
        r#"{"type":"user","message":{"content":"human question"}}"#,
    )
    .unwrap();
    let mut snapshots = 0;
    let mut reads = 0;
    let outcomes = reclassify_sessions_observed(&mut conn, false, false,
        |file, path, source, id| {
            reads += 1;
            if reads == 1 {
                other.execute("UPDATE messages SET text = '<command-message>run</command-message>' WHERE session_id = 'new'", []).unwrap();
            }
            read_classification_origin(file, path, source, id)
        },
        |phase| {
            if matches!(phase, ClassifyPhase::Snapshot) {
                snapshots += 1;
                if snapshots == 1 {
                    other.execute("INSERT INTO sessions(session_id, source, file_path) VALUES ('new', 'claude', ?1), ('missing', 'claude', '/missing')", [log.to_str().unwrap()]).unwrap();
                    other.execute("INSERT INTO messages(session_id, role, text) VALUES ('new', 'user', 'human question')", []).unwrap();
                }
            }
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
fn source_changes_during_read_and_before_apply_discard_old_candidates() {
    for boundary in ["before_read", "after_read", "before_apply"] {
        for mutation in ["append", "replace", "delete", "recover", "permissions"] {
            if boundary == "before_read" && !matches!(mutation, "replace" | "delete") {
                continue;
            }
            let (root, mut conn, _other) = fixture();
            let log = root.path().join("a.jsonl");
            if mutation == "recover" {
                fs::remove_file(&log).unwrap();
            }
            let mut changed = false;
            let retries = Cell::new(0);
            let mutate = || match mutation {
                "append" => {
                    use std::io::Write;
                    writeln!(
                        fs::OpenOptions::new().append(true).open(&log).unwrap(),
                        "\n{{\"type\":\"user\",\"sessionId\":\"another-session\"}}"
                    )
                    .unwrap();
                }
                "replace" | "recover" => {
                    let replacement = root.path().join("replacement");
                    fs::write(
                        &replacement,
                        "{\"type\":\"user\",\"message\":{\"content\":\"now interactive\"}}\n",
                    )
                    .unwrap();
                    fs::rename(replacement, &log).unwrap();
                }
                "delete" => fs::remove_file(&log).unwrap(),
                "permissions" => {
                    let mut permissions = fs::metadata(&log).unwrap().permissions();
                    permissions.set_readonly(true);
                    fs::set_permissions(&log, permissions).unwrap();
                }
                _ => unreachable!(),
            };
            let mutate_once = RefCell::new(|| {
                if !changed {
                    mutate();
                    changed = true;
                }
            });
            let outcomes = reclassify_sessions_observed(
                &mut conn,
                true,
                false,
                |file, path, source, id| {
                    if boundary == "before_read" {
                        (mutate_once.borrow_mut())();
                    }
                    let origin = read_classification_origin(file, path, source, id);
                    if boundary == "before_read"
                        && id == "a"
                        && retries.get() == 0
                        && matches!(mutation, "replace" | "delete")
                    {
                        assert_eq!(origin, Ok(true));
                    }
                    if boundary == "after_read" {
                        (mutate_once.borrow_mut())();
                    }
                    origin
                },
                |phase| {
                    if boundary == "before_apply" && matches!(phase, ClassifyPhase::Prepared) {
                        (mutate_once.borrow_mut())();
                    }
                    if matches!(phase, ClassifyPhase::Retry) {
                        retries.set(retries.get() + 1);
                    }
                },
            )
            .unwrap();
            assert_eq!(retries.get(), 1, "{boundary}/{mutation}");
            assert_eq!(outcomes.len(), 2);
            let expected = if mutation == "permissions" {
                "automated"
            } else {
                "interactive"
            };
            assert_eq!(
                labels(&conn)[0].1.as_deref(),
                Some(expected),
                "{boundary}/{mutation}"
            );
        }
    }
}

#[test]
fn persistent_file_conflicts_and_busy_writer_leave_all_labels_unchanged() {
    for busy in [false, true] {
        let (root, mut conn, other) = fixture();
        conn.busy_timeout(Duration::ZERO).unwrap();
        if busy {
            other.execute_batch("BEGIN IMMEDIATE").unwrap();
        }
        let before = labels(&conn);
        let error = reclassify_sessions_observed(
            &mut conn,
            true,
            false,
            read_classification_origin,
            |phase| {
                if !busy && matches!(phase, ClassifyPhase::Prepared) {
                    use std::io::Write;
                    writeln!(
                        fs::OpenOptions::new()
                            .append(true)
                            .open(root.path().join("a.jsonl"))
                            .unwrap()
                    )
                    .unwrap();
                }
            },
        )
        .err()
        .expect("must exhaust retries");
        assert_retryable(&error);
        assert_eq!(labels(&conn), before);
    }
}

#[test]
fn failed_or_interrupted_apply_rolls_back_earlier_classification_updates() {
    for interrupt in [false, true] {
        let (_root, mut conn, _other) = fixture();
        let before = labels(&conn);
        if interrupt {
            let interrupted = catch_unwind(AssertUnwindSafe(|| {
                reclassify_sessions_observed(
                    &mut conn,
                    true,
                    false,
                    read_classification_origin,
                    |phase| {
                        if matches!(phase, ClassifyPhase::Updated) {
                            panic!("interrupt after the first update");
                        }
                    },
                )
                .unwrap();
            }));
            assert!(interrupted.is_err());
        } else {
            conn.execute_batch("CREATE TEMP TRIGGER reject_second BEFORE UPDATE ON sessions WHEN NEW.session_id = 'b' BEGIN SELECT RAISE(ABORT, 'synthetic apply failure'); END;").unwrap();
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

#[test]
fn repeated_classification_counts_candidates_without_physical_updates() {
    let (_root, mut conn, _other) = fixture();
    assert_eq!(
        reclassify_sessions(&mut conn, true, false).unwrap().len(),
        2
    );
    conn.execute_batch("CREATE TEMP TRIGGER reject_redundant BEFORE UPDATE ON sessions BEGIN SELECT RAISE(ABORT, 'redundant update'); END;").unwrap();
    let before = conn.total_changes();
    assert_eq!(
        reclassify_sessions(&mut conn, true, false).unwrap().len(),
        2
    );
    assert_eq!(conn.total_changes(), before);
}
