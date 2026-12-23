use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc;
use std::thread;

use super::*;
use crate::db::open_db_readonly;
use crate::model::{DegradedReason, EmbedderLoad};
use crate::test_support::{
    SessionLogs, TestSql as _, failing_model, mock_loader, printed_json_without_stage_timings,
    single_file_embedding_report,
};
use rusqlite::{Connection, TransactionBehavior};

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
}

impl Run {
    fn expected(self) -> Vec<String> {
        let start = "started (not yet complete)";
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
        stage("model_load_probe", &[start]);
        stage(
            "enumeration",
            &[start, "complete; unavailable roots reported separately"],
        );
        stage("model_load_probe_wait", &[start, "complete"]);
        stage("model_load_probe", &[probe]);
        stage("fts_transaction", &[start]);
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
        let writer_path = path.clone();
        let (model_awaited, awaiting) = mpsc::channel();
        let (loaded, completion) = mpsc::channel();
        let (observer, lines) = recording_with(move |_, line| {
            if line.starts_with("index: model_load_probe_wait: started") {
                model_awaited.send(()).unwrap();
            } else if line.starts_with("index: model_load_probe_wait: complete") {
                completion
                    .try_recv()
                    .expect("model loading finished before the wait completed");
            }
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
            move || {
                awaiting
                    .recv_timeout(Duration::from_secs(30))
                    .expect("logs are enumerated while the model loads");
                let mut writer = Connection::open(writer_path).unwrap();
                writer.busy_timeout(Duration::ZERO).unwrap();
                writer
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .expect("another connection can write while the model loads");
                loaded.send(()).unwrap();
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
            let snapshot = &output.json()["observations"];
            assert_eq!(observed, snapshot.to_string());
            let total = snapshot["seconds"]["total"].as_f64().unwrap();
            for key in ["model_load_probe", "model_load_probe_wait"] {
                let seconds = snapshot["seconds"][key].as_f64().unwrap();
                assert!(
                    seconds > 0.0 && seconds <= total,
                    "{key}={seconds}, total={total}"
                );
            }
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
        let note = &output.notes[0];
        assert_eq!(note.contains("recall model download"), missing);
        if !missing {
            assert!(
                note.contains("unavailable") && !note.contains("download"),
                "{note}"
            );
        }
    }
}

#[test]
fn interactive_progress_tracks_each_stages_units_and_preserves_the_saved_counts() {
    let observer = Observer::human(false);
    observer.set_counts([("files_discovered", 5)]);
    for (name, total) in [("parse_fts", 5), ("chunking", 3)] {
        let mut stage = observer.stage(name);
        stage.progress(0, total);
        stage.progress(2, total);
        let bar = stage.bar.as_ref().unwrap();
        assert_eq!(bar.length(), Some(total as u64));
        assert_eq!(bar.position(), 2);
    }
    let logs = SessionLogs::new("claude", "session.jsonl");
    fs::write(
        &logs.file,
        r#"{"type":"user","message":{"role":"user","content":"hello"}}"#,
    )
    .unwrap();
    let out = logs.run_observed(true, mock_loader, observer).unwrap();
    assert_eq!(out.json()["observations"]["counts"]["chunks_saved"], 1);
    assert_eq!(out.json()["embedded"], 1);
}

#[test]
fn model_time_covers_the_whole_load_and_the_wait_covers_only_what_indexing_waited_for() {
    let logs = SessionLogs::new("claude", "session.jsonl");
    let (loaded, awaiting) = mpsc::channel();
    let (observer, lines) = recording_with(move |_, line| {
        if line.starts_with("index: enumeration: complete") {
            awaiting.recv_timeout(Duration::from_secs(30)).unwrap();
            thread::sleep(Duration::from_millis(500));
        }
    });
    let model = move || {
        thread::sleep(Duration::from_millis(200));
        loaded.send(()).unwrap();
        mock_loader()
    };
    let output = logs.run_observed(false, model, observer).unwrap();
    let seconds = &output.json()["observations"]["seconds"];
    let of = |key: &str| seconds[key].as_f64().unwrap_or_default();
    assert!(of("model_load_probe") >= 0.2, "{seconds}");
    assert!(of("total") - of("model_load_probe") > 0.25, "{seconds}");
    assert!(
        of("model_load_probe_wait") < of("model_load_probe"),
        "{seconds}"
    );
    for (key, state) in [
        ("model_load_probe", "ready"),
        ("model_load_probe_wait", "complete"),
    ] {
        let line = format!("index: {key}: {state} ({:.6}s)", of(key));
        assert!(lines.borrow().contains(&line), "{line}");
    }
}

#[test]
fn progress_lists_completed_stages_above_the_current_stage() {
    for (force, command) in [(false, "index"), (true, "rebuild")] {
        let observer = Observer::human(force);
        observer.set_counts([
            ("files_discovered", 35255),
            ("files_updated_committed", 127),
            ("sessions_chunked_committed", 94),
        ]);
        observer.add_seconds("enumeration", 0.957);
        observer.add_seconds("fts_transaction", 2.38);
        let chunking = observer.progress_bar("Chunking", Some(94)).unwrap();
        let header = chunking.prefix();
        assert!(header.starts_with(&format!("  recall {command}\n")));
        assert!(header.contains("35,255 files"));
        assert!(header.contains("127 updated"));
        assert!(!header.contains("94 sessions"));
        drop(chunking);
        observer.add_seconds("chunking", 0.034);
        let embedding = observer
            .progress_bar("Embeddings saved", Some(549))
            .unwrap();
        assert!(embedding.prefix().contains("94 sessions"));
        assert!(embedding.prefix().contains("0.03s"));
        drop(embedding);
        observer.start_embedding(549);
        observer.set_counts([("chunks_saved", 549)]);
        let compact = observer.stage("compaction");
        let header = compact.bar.as_ref().unwrap().prefix();
        assert!(header.contains("✓ Embedding"));
        assert!(header.contains("549 saved"));
    }
}
