use crate::test_support::TestSql as _;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::thread;

use super::*;
use crate::db::{open_db, open_db_readonly};
use crate::model::{DegradedReason, EmbedderLoad};
use crate::test_support::{
    SessionLogs, failing_model, mock_loader, printed_json_without_stage_timings,
    single_file_embedding_report,
};

#[test]
fn a_stage_ends_once_and_accounts_for_its_time_before_reporting_the_outcome() {
    for (finish, work_panics, reporter_panics) in [
        (false, false, false),
        (false, true, false),
        (true, false, false),
        (true, false, true),
        (false, false, true),
    ] {
        let (observer, lines) = recording_with(move |_, line| {
            if reporter_panics && (line.contains(": saved (") || line.contains(": unfinished;")) {
                panic!("injected reporter failure");
            }
        });
        observer.add_seconds("save", 1.0);
        let start = Instant::now() - Duration::from_secs(2);
        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut stage = observer.stage("save");
            stage.start = start;
            if finish {
                stage.finish("saved");
            } else if work_panics {
                panic!("injected work failure");
            }
        }));
        assert_eq!(result.is_err(), work_panics || reporter_panics);
        assert!((3.0..=1.0 + start.elapsed().as_secs_f64()).contains(&observer.seconds("save")));
        let expected = if finish {
            "index: save: saved"
        } else {
            "index: save: unfinished; only earlier commit notifications confirm saves"
        };
        assert_eq!(
            stable_lines(&lines.borrow()),
            ["index: save: started (not yet complete)", expected]
        );
        let summary = format!("index: observations: {}", observer.snapshot());
        drop(observer);
        assert_eq!(lines.borrow()[2..], [summary]);
    }
}

#[test]
fn intermediate_progress_is_throttled_but_completed_progress_is_always_reported() {
    let (observer, lines) = recording();
    let mut stage = observer.stage("parse");
    stage.progress(1, 4);
    stage.last = Instant::now() - Duration::from_secs(2);
    stage.progress(2, 4);
    stage.progress(3, 4);
    stage.progress(4, 4);
    stage.progress(0, 0);
    stage.last = Instant::now() - Duration::from_secs(2);
    stage.progress(5, 4);
    assert_eq!(
        lines.borrow()[1..],
        [
            "index: parse: processed=2/4 unprocessed=2 committed=0",
            "index: parse: processed=4/4 unprocessed=0 committed=0",
            "index: parse: processed=0/0 unprocessed=0 committed=0",
            "index: parse: processed=5/4 unprocessed=0 committed=0",
        ]
    );
}

#[derive(Clone, Copy, PartialEq)]
enum Run {
    First,
    Unchanged,
    Appended,
    Unavailable,
    FailedBackfill,
}

impl Run {
    fn expected(self) -> Vec<String> {
        let start = "started (not yet complete)";
        let unfinished = "unfinished; only earlier commit notifications confirm saves";
        let one = "processed=1/1 unprocessed=0 committed=0";
        let mut trace = Vec::new();
        let mut stage = |name, events: &[&str]| {
            trace.extend(events.iter().map(|event| format!("index: {name}: {event}")));
        };
        let (probe, extracted) = match self {
            Self::Unavailable => ("unavailable; embedding deferred", "complete"),
            _ => ("ready", "complete; identity snapshot"),
        };
        stage("total", &[start]);
        stage("database_open", &[start, "complete"]);
        stage("model_load_probe", &[start, probe]);
        stage("fts_transaction", &[start]);
        stage(
            "enumeration",
            &[start, "complete; unavailable roots reported separately"],
        );
        stage("index_prepare", &[start, "complete"]);
        stage(
            "parse_fts",
            &[start, one, "processed; awaiting FTS transaction commit"],
        );
        stage("fts_transaction", &["committed"]);
        stage("fts_finalize", &[start, "complete"]);
        if self == Self::First {
            stage("chunking", &[start, one, "committed"]);
        } else {
            stage("chunking", &[start, "no pending sessions"]);
        }
        if self == Self::FailedBackfill {
            stage("legacy_backfill", &[start, unfinished]);
            stage("total", &[unfinished]);
            return trace;
        }
        stage("legacy_backfill", &[start, "committed"]);
        stage("pending_extraction", &[start, extracted]);
        stage("embedding counts", &["<counts>"]);
        if matches!(self, Self::First | Self::Appended) {
            stage("pending_extraction", &[start, "page loaded"]);
            stage("inference", &[start, "complete; not saved"]);
            stage("embedding_db_save", &[start, "committed"]);
            stage("embedding counts", &["<counts>"]);
        }
        stage(
            "total",
            &["complete; see counts for deferred or failed work"],
        );
        trace
    }
}

#[test]
fn index_announces_its_work_in_order_and_each_commit_is_visible_to_another_reader() {
    let logs = SessionLogs::new("claude", "session.jsonl");
    let line = r#"{"type":"user","message":{"role":"user","content":"PRIVATE_BODY_SENTINEL"}}"#;
    fs::write(&logs.file, line).unwrap();
    let run = |kind: Run, messages: i64, model: EmbedderLoad| {
        let path = logs.db_path();
        let (observer, lines) = recording_with(move |_, line| {
            let Some((stage, _)) = line
                .strip_prefix("index: ")
                .and_then(|s| s.split_once(": committed ("))
            else {
                return;
            };
            let (sql, expected) = match stage {
                "fts_transaction" => ("SELECT count(*) FROM messages", messages),
                "chunking" => (
                    "SELECT (SELECT count(*) FROM sessions WHERE chunks_indexed = 2) = 1 AND EXISTS (SELECT 1 FROM qa_chunks)",
                    1,
                ),
                "embedding_db_save" => ("SELECT EXISTS (SELECT 1 FROM vec_chunks)", 1),
                _ => return,
            };
            let (reader, _) = open_db_readonly(&path).unwrap();
            assert_eq!(
                reader.scalar::<i64>(sql, []),
                expected,
                "another connection must see {stage} committed"
            );
        });
        let outcome = logs.run_observed(
            false,
            || {
                assert_eq!(
                    lines.borrow().last().map(String::as_str),
                    Some("index: model_load_probe: started (not yet complete)")
                );
                thread::sleep(Duration::from_millis(20));
                model
            },
            observer,
        );
        let mut lines = lines.borrow_mut();
        assert!(
            lines
                .iter()
                .all(|line| !line.contains("PRIVATE_BODY_SENTINEL"))
        );
        let summary = lines.pop().unwrap();
        let observed = summary.strip_prefix("index: observations: ").unwrap();
        for line in lines.iter_mut() {
            if line.starts_with("index: embedding counts: ") {
                *line = "index: embedding counts: <counts>".into();
            }
        }
        assert_eq!(stable_lines(&lines), kind.expected());
        if let Ok(output) = &outcome {
            let snapshot = &output.data["observations"];
            assert_eq!(observed, snapshot.to_string());
            assert!(snapshot["seconds"]["model_load_probe"].as_f64().unwrap() >= 0.020);
            if kind != Run::Unavailable {
                let appended = u64::from(kind == Run::Appended);
                let first = u64::from(kind == Run::First);
                let saved = first + appended;
                let expected = single_file_embedding_report(
                    saved > 0,
                    saved,
                    0,
                    saved * 21,
                    &[
                        ("chunks_matched_committed", appended),
                        ("embeddings_reused_committed", appended),
                        ("chunks_reconciled_created_committed", appended),
                        ("sessions_chunk_pending", first),
                        ("chunks_created_committed", first),
                    ],
                );
                assert_eq!(printed_json_without_stage_timings(output), expected);
            }
        }
        outcome
    };
    run(Run::First, 1, mock_loader()).unwrap();
    run(Run::Unchanged, 1, mock_loader()).unwrap();
    fs::write(&logs.file, format!("{line}\n{line}\n")).unwrap();
    run(Run::Appended, 2, mock_loader()).unwrap();
    for (loader, missing) in [
        (Err(DegradedReason::NotInstalled), true),
        (Ok(failing_model()), false),
    ] {
        let output = run(Run::Unavailable, 2, loader).unwrap();
        let note = &output.notes[0].text;
        assert_eq!(note.contains("recall model download"), missing);
        if !missing {
            assert!(
                note.contains("unavailable") && !note.contains("download"),
                "{note}"
            );
        }
    }

    let conn = open_db(&logs.db_path()).unwrap();
    conn.batch("UPDATE sessions SET files_scanned=NULL; UPDATE qa_chunks SET src_rowid_lo=NULL, src_rowid_hi=NULL;");
    run(Run::Unchanged, 2, mock_loader()).unwrap();
    let unlinked: i64 = conn.scalar("SELECT (SELECT count(*) FROM sessions WHERE files_scanned IS NULL) + (SELECT count(*) FROM qa_chunks WHERE src_rowid_lo IS NULL)", []);
    assert_eq!(unlinked, 0, "both legacy backfills must complete");
    conn.batch("UPDATE sessions SET files_scanned=NULL; CREATE TRIGGER fail_backfill BEFORE UPDATE OF files_scanned ON sessions BEGIN SELECT RAISE(ABORT, 'injected backfill failure'); END;");
    let err = run(Run::FailedBackfill, 2, mock_loader()).unwrap_err();
    assert!(err.to_string().contains("injected backfill failure"));
}
