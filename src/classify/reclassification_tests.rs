use super::*;
use crate::db::{open_db, setup_test_db};
use crate::test_support::{TestSql as _, append_log};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::{fs, time::Duration};

#[test]
fn changing_inputs_retry_the_whole_classification_and_never_publish_partial_results() {
    use ClassifyPhase::*;
    for race in [
        "writer",
        "append",
        "replace",
        "commit",
        "restore",
        "before_apply",
    ] {
        for conflicts in 0..=3 {
            for preview in [false, true] {
                let (dir, mut db) = setup_test_db();
                let log = dir.path().join("a.jsonl");
                let turn = r#"{"type":"user","isSidechain":true,"message":{"content":"test"}}"#;

                for id in ["a", "b"] {
                    let log = dir.path().join(format!("{id}.jsonl"));
                    fs::write(&log, turn).unwrap();
                    db.run(
                        "INSERT INTO sessions(session_id,source,file_path) VALUES(?,'claude',?)",
                        (id, log.to_str().unwrap()),
                    );
                }
                let other = open_db(&dir.path().join("test.db")).unwrap();
                db.busy_timeout(Duration::ZERO).unwrap();
                if race == "writer" && conflicts > 0 {
                    other.batch("BEGIN IMMEDIATE");
                }
                let mut retries = 0;
                let result =
                    reclassify_sessions_observed(&mut db, true, preview, |phase| match phase {
                        Retry => {
                            retries += 1;
                            if race == "writer" && retries == conflicts {
                                other.batch("ROLLBACK");
                            }
                        }
                        AfterRead("a", origin) if retries < conflicts => {
                            assert_eq!(origin, Ok(true));
                            match race {
                                "append" => append_log(&log, "\n"),
                                "replace" => {
                                    let new = log.with_extension("new");
                                    fs::write(&new, turn).unwrap();
                                    let modified = fs::metadata(&log).unwrap().modified().unwrap();
                                    File::options()
                                        .write(true)
                                        .open(&new)
                                        .unwrap()
                                        .set_modified(modified)
                                        .unwrap();
                                    fs::rename(new, &log).unwrap();
                                }
                                _ => {}
                            }
                        }
                        Prepared if retries < conflicts => match race {
                            "commit" => other.batch("UPDATE sessions SET slug=random()"),
                            "restore" => other.batch(
                                "UPDATE sessions SET slug='x'; UPDATE sessions SET slug=NULL",
                            ),
                            "before_apply" => append_log(&log, "\n"),
                            _ => {}
                        },
                        _ => {}
                    });
                let expected = if preview && !matches!(race, "append" | "replace") {
                    0
                } else {
                    conflicts
                };
                assert_eq!(retries, expected, "{race}");
                if retries == 3 {
                    assert!(matches!(
                        result.err().unwrap().downcast_ref(),
                        Some(RecallError::TempFailure(_))
                    ));
                } else {
                    let (rows, _) = result.unwrap();
                    assert_eq!(rows.len(), 2);
                    assert!(rows.iter().all(|r| r.automated));
                }
                db.assert_count(
                    "sessions WHERE session_type='automated'",
                    if preview || retries == 3 { 0 } else { 2 },
                );
            }
        }
    }
}

#[test]
fn classification_rolls_back_both_sql_failures_and_interrupts() {
    let (_dir, mut db) = setup_test_db();
    db.seed_session("a");
    db.seed_session("b");
    let interrupted = catch_unwind(AssertUnwindSafe(|| {
        reclassify_sessions_observed(&mut db, true, false, |phase| {
            assert!(!matches!(phase, ClassifyPhase::Updated));
        })
        .unwrap()
    }));
    assert!(interrupted.is_err());
    db.assert_count("sessions WHERE session_type IS NULL", 2);
    db.batch("CREATE TEMP TRIGGER reject BEFORE UPDATE ON sessions WHEN NEW.session_id='b' BEGIN SELECT RAISE(ABORT,'refused'); END;");
    assert!(
        reclassify_sessions(&mut db, true, false)
            .err()
            .unwrap()
            .to_string()
            .contains("refused")
    );
    db.assert_count("sessions WHERE session_type IS NULL", 2);
    db.batch("DROP TABLE messages");
    for preview in [false, true] {
        let err = reclassify_sessions(&mut db, true, preview).err().unwrap();
        assert_eq!(err.to_string().contains("recall rebuild"), preview);
    }
}

#[test]
fn retry_reads_new_sessions_and_recomputes_labels_from_the_latest_first_turn() {
    use ClassifyPhase::*;
    let (dir, mut db) = setup_test_db();
    let writer = open_db(&dir.path().join("test.db")).unwrap();
    let log = dir.path().join("new.jsonl");
    fs::write(&log, r#"{"type":"user","message":{"content":"question"}}"#).unwrap();
    let mut attempt = 0;
    let (result, _) =
        reclassify_sessions_observed(&mut db, false, false, |phase| match (attempt, phase) {
            (0, Snapshot) => {
                writer.run(
                    "INSERT INTO sessions(session_id,source,file_path) VALUES ('new','claude',?)",
                    [log.to_str().unwrap()],
                );
                writer.seed_message("new", "user", "question");
            }
            (1, BeforeRead) => writer.batch("UPDATE messages SET text='<command-message>run'"),
            (_, Retry) => attempt += 1,
            _ => {}
        })
        .unwrap();
    assert_eq!(result.len(), 1);
    assert!(result[0].automated);
    db.assert_strings("SELECT session_type FROM sessions", &["automated"]);
}
