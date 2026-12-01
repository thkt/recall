use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::thread;

use super::*;
use crate::commands::index::index_and_report_observed;
use crate::db::{open_db, open_db_readonly};
use crate::embedder::{EmbedOptions, MockEmbedder};
use crate::embedding::Embed;
use crate::indexer::IndexOptions;
use crate::model::DegradedReason;
use tempfile::TempDir;

#[test]
fn a_stage_ends_once_and_accounts_for_its_time_before_reporting_the_outcome() {
    for (finish, work_panics, reporter_panics) in [
        (false, false, false),
        (false, true, false),
        (true, false, false),
        (true, false, true),
        (false, false, true),
    ] {
        let lines = Rc::new(RefCell::new(Vec::new()));
        let output = Rc::clone(&lines);
        let observer = Observer::with_reporter(move |line| {
            output.borrow_mut().push(line.to_owned());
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
    let stage = observer.stage("parse");
    stage.progress(1, 4);
    stage.last.set(Instant::now() - Duration::from_secs(2));
    stage.progress(2, 4);
    stage.progress(3, 4);
    stage.progress(4, 4);
    stage.progress(0, 0);
    stage.last.set(Instant::now() - Duration::from_secs(2));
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
    fn expected(self) -> String {
        let probe = if self == Self::Unavailable {
            "unavailable; embedding deferred"
        } else {
            "ready"
        };
        let mut trace = format!(
            "index: total: started (not yet complete)
index: database_open: started (not yet complete)
index: database_open: complete
index: model_load_probe: started (not yet complete)
index: model_load_probe: {probe}
index: fts_transaction: started (not yet complete)
index: enumeration: started (not yet complete)
index: enumeration: complete; unavailable roots reported separately
index: index_prepare: started (not yet complete)
index: index_prepare: complete
index: parse_fts: started (not yet complete)
index: parse_fts: processed=1/1 unprocessed=0 committed=0
index: parse_fts: processed; awaiting FTS transaction commit
index: fts_transaction: committed
index: fts_finalize: started (not yet complete)
index: fts_finalize: complete
index: chunking: started (not yet complete)
"
        );
        trace.push_str(if self == Self::First {
            "index: chunking: processed=1/1 unprocessed=0 committed=0\nindex: chunking: committed\n"
        } else {
            "index: chunking: no pending sessions\n"
        });
        trace.push_str("index: legacy_backfill: started (not yet complete)\n");
        if self == Self::FailedBackfill {
            trace.push_str("index: legacy_backfill: unfinished; only earlier commit notifications confirm saves\nindex: total: unfinished; only earlier commit notifications confirm saves");
            return trace;
        }
        trace.push_str("index: legacy_backfill: committed\nindex: pending_extraction: started (not yet complete)\n");
        trace.push_str(if self == Self::Unavailable {
            "index: pending_extraction: complete\n"
        } else {
            "index: pending_extraction: complete; identity snapshot\n"
        });
        trace.push_str("index: embedding counts\n");
        if matches!(self, Self::First | Self::Appended) {
            trace.push_str(
                "index: pending_extraction: started (not yet complete)
index: pending_extraction: page loaded
index: inference: started (not yet complete)
index: inference: complete; not saved
index: embedding_db_save: started (not yet complete)
index: embedding_db_save: committed
index: embedding counts
",
            );
        }
        trace.push_str("index: total: complete; see counts for deferred or failed work");
        trace
    }
}

#[test]
fn index_announces_its_work_in_order_and_each_commit_is_visible_to_another_reader() {
    let dir = TempDir::new().unwrap();
    let source = dir.path().join("source");
    fs::create_dir(&source).unwrap();
    let file = source.join("session.jsonl");
    let line = r#"{"type":"user","message":{"role":"user","content":"PRIVATE_BODY_SENTINEL"}}"#;
    fs::write(&file, line).unwrap();
    let absent = dir.path().join("absent");
    let options = IndexOptions::incremental(&source, &absent);
    let db = dir.path().join("index.db");
    let run = |kind: Run, messages: i64, model: Result<Arc<dyn Embed>, DegradedReason>| {
        let lines = Rc::new(RefCell::new(Vec::new()));
        let output = Rc::clone(&lines);
        let path = db.clone();
        let observer = Observer::with_reporter(move |line| {
            output.borrow_mut().push(line.to_owned());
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
                reader.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap(),
                expected,
                "another connection must see {stage} committed"
            );
        });
        let outcome = index_and_report_observed(
            &Some(db.clone()),
            &options,
            || {
                let lines = lines.borrow();
                assert!(
                    lines
                        .iter()
                        .any(|l| l.contains("model_load_probe: started"))
                );
                assert!(!lines.iter().any(|l| l.contains("enumeration: started")));
                thread::sleep(Duration::from_millis(20));
                model
            },
            EmbedOptions::default(),
            observer,
        );
        let mut lines = lines.borrow_mut();
        let summary = lines.pop().unwrap();
        let observed = summary.strip_prefix("index: observations: ").unwrap();
        assert!(
            !summary.contains("PRIVATE_BODY_SENTINEL")
                && !lines.iter().any(|l| l.contains("PRIVATE_BODY_SENTINEL"))
        );
        let actual: Vec<_> = stable_lines(&lines)
            .into_iter()
            .map(|line| {
                if line.starts_with("index: embedding counts: ") {
                    "index: embedding counts".to_owned()
                } else {
                    line
                }
            })
            .collect();
        assert_eq!(actual.join("\n"), kind.expected());
        if let Ok(output) = &outcome {
            let snapshot = &output.data["observations"];
            assert_eq!(observed, snapshot.to_string());
            assert!(snapshot["seconds"]["model_load_probe"].as_f64().unwrap() >= 0.020);
            if kind != Run::Unavailable {
                let counts = &snapshot["counts"];
                let updated = usize::from(kind != Run::Unchanged);
                for (name, value) in [
                    ("files_discovered", 1),
                    ("files_updated", updated),
                    ("files_updated_committed", updated),
                    ("files_unchanged", 1 - updated),
                    ("files_remaining", 0),
                    ("chunks_remaining_snapshot", 0),
                    ("inference_chunks", updated),
                    ("inference_batches", updated),
                    (
                        "embeddings_reused_committed",
                        usize::from(kind == Run::Appended),
                    ),
                ] {
                    assert_eq!(counts[name], value, "{name}");
                }
                if kind == Run::Unchanged {
                    for key in [
                        "chunks_pending_snapshot",
                        "chunks_unattempted",
                        "chunks_saved",
                    ] {
                        assert_eq!(counts[key], 0, "{key}");
                    }
                }
            }
        }
        outcome
    };
    let ready = || -> Result<Arc<dyn Embed>, DegradedReason> { Ok(Arc::new(MockEmbedder::new())) };
    let first = run(Run::First, 1, ready()).unwrap();
    assert_eq!(first.data["embedded"], 1);
    assert_eq!(first.data["failed_count"], 0);
    assert_eq!(first.data["observations"]["counts"]["sessions_stored"], 1);
    run(Run::Unchanged, 1, ready()).unwrap();
    fs::write(&file, format!("{line}\n{line}\n")).unwrap();
    run(Run::Appended, 2, ready()).unwrap();
    for (loader, missing) in [
        (Err(DegradedReason::NotInstalled), true),
        (
            Ok(Arc::new(MockEmbedder::failing_after(0)) as Arc<dyn Embed>),
            false,
        ),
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

    let conn = open_db(&db).unwrap();
    conn.execute_batch("UPDATE sessions SET files_scanned=NULL; UPDATE qa_chunks SET src_rowid_lo=NULL, src_rowid_hi=NULL;").unwrap();
    run(Run::Unchanged, 2, ready()).unwrap();
    let unlinked: i64 = conn.query_row("SELECT (SELECT count(*) FROM sessions WHERE files_scanned IS NULL) + (SELECT count(*) FROM qa_chunks WHERE src_rowid_lo IS NULL)",[],|r| r.get(0)).unwrap();
    assert_eq!(unlinked, 0, "both legacy backfills must complete");
    conn.execute_batch("UPDATE sessions SET files_scanned=NULL; CREATE TRIGGER fail_backfill BEFORE UPDATE OF files_scanned ON sessions BEGIN SELECT RAISE(ABORT, 'injected backfill failure'); END;").unwrap();
    let err = run(Run::FailedBackfill, 2, ready()).unwrap_err();
    assert!(err.to_string().contains("injected backfill failure"));
}
