use crate::test_support::TestSql as _;
use crate::test_support::claude::question as question_record;
use crate::test_support::diagnostic;
use clap::Parser as _;
use std::sync::Arc;
use std::time::Duration;
mod compaction;

use std::fs;

use rusqlite::{Connection, types::Value::Blob};

use crate::db::embeddings;
use crate::output::render_text_notes;
use crate::test_support::{
    LOG_THAT_EDITS_A_FILE, ORPHAN_ID, SessionLogs, append_log, failing_model, mock_loader,
    printed_envelope, printed_json_without_stage_timings, seed_orphan_vector,
    single_file_embedding_report, stored_session_rows,
};
use crate::{parser, search};

use super::*;

use crate::test_support::counts::{self, ONE_SESSION_PARSED_AND_CHUNKED, index_report};

const ONE_SESSION_PRESERVED_NOTE: &str = "preserved embeddings for 1 session(s) the model could not rebuild this run — semantic search for them stays intact; re-run `recall index` once the model can embed again to refresh any that changed";

#[test]
fn index_and_rebuild_keep_current_text_searchable_with_or_without_embeddings() {
    for available in [true, false] {
        let index = SessionLogs::with_question();
        if available {
            fs::create_dir(&index.codex).unwrap();
        }
        for rebuild in [false, true] {
            let replaced = rebuild && !available;
            if replaced {
                index.write("s1.jsonl", "betaword replaced");
            } else if rebuild {
                fs::remove_dir(&index.codex).unwrap();
                seed_orphan_vector(&index.db());
            }
            let model = Arc::new(embedder::MockEmbedder::new());
            let outcome = index.run(rebuild, || {
                if available {
                    Ok(model.clone())
                } else {
                    missing_model()
                }
            });
            let vectors = embeddings(&index.db());
            let expected = if available {
                assert_eq!(
                    model.captured_batch_options(),
                    [embedder::EmbedOptions::default()]
                );
                assert_eq!(vectors.len(), 1);
                assert_ne!(vectors[0].1, ORPHAN_ID);
                assert!(matches!(vectors[0], (_, _, Some(0), Blob(_))));
                single_file_embedding_report(true, 1, 0, 20, &[])
            } else {
                assert!(vectors.is_empty());
                index_report(
                    ONE_SESSION_PARSED_AND_CHUNKED,
                    &[counts::MISSING_MODEL_NOTE],
                )
            };
            assert_eq!(printed_json_without_stage_timings(&outcome), expected);
            let hits = if replaced { (0, 1) } else { (1, 0) };
            assert_eq!((index.hits("quokka"), index.hits("betaword")), hits);
        }
    }
}

#[test]
fn legacy_file_backfill_records_touched_files_and_parse_loss_without_changing_messages_chunks_or_embeddings()
 {
    let index = SessionLogs::new("claude", "s1.jsonl");
    for (name, tail) in [("a", "\ninvalid JSON\n"), ("b", "")] {
        let body = LOG_THAT_EDITS_A_FILE.replace("edited.rs", &format!("marker_{name}.rs"));
        fs::write(
            index.claude.join(format!("{name}.jsonl")),
            format!("{body}{tail}"),
        )
        .unwrap();
    }
    let partial = index.claude.join("a.jsonl");
    index.run(false, mock_loader);
    let conn = index.db();
    conn.batch("UPDATE sessions SET files_scanned = NULL; DELETE FROM session_files; DELETE FROM parse_diagnostics;");
    let saved = stored_session_rows(&conn, None);
    conn.assert_strings(
        "SELECT json_array((SELECT group_concat(rowid ORDER BY rowid) FROM messages),
                           (SELECT group_concat(id ORDER BY id) FROM qa_chunks),
                           (SELECT group_concat(chunk_id ORDER BY chunk_id) FROM vec_chunks))",
        &[r#"["1,2,3,4","1,2","1,2"]"#],
    );
    let outcome = index.run(false, mock_loader);

    let path = partial.display();
    let counts = &[
        ("files_unchanged", 2),
        ("pending_body_bytes_peak", 0),
        ("pending_metadata_bytes", 0),
        ("pending_page_chunks_peak", 0),
        ("pending_pages", 0),
        ("sessions_stored", 2),
    ];
    let note = counts::invalid_lines_note(path, 1, 0);
    let mut expected = index_report(counts, &[&note]);
    expected["data"]["parse_diagnostics"] =
        json!([counts::claude_diagnostic(&partial, [1, 0, 0], false)]);
    assert_eq!(printed_json_without_stage_timings(&outcome), expected);
    assert_eq!(stored_session_rows(&conn, None)[1..4], saved[1..4]);
    conn.assert_strings(
        "SELECT session_id || ' ' || path FROM session_files ORDER BY path",
        &["a /proj/marker_a.rs", "b /proj/marker_b.rs"],
    );
}

impl SessionLogs {
    fn with_question() -> Self {
        let index = Self::new("claude", "s1.jsonl");
        fs::write(&index.file, question_record("quokka rebuild probe")).unwrap();
        index
    }

    pub(crate) fn db_path(&self) -> PathBuf {
        self.tmp.path().join("recall.db")
    }

    fn run(&self, force: bool, model: impl FnOnce() -> EmbedderLoad) -> CommandOutput {
        self.run_observed(force, model, index_observer::Observer::stderr())
            .unwrap()
    }

    pub(crate) fn run_observed(
        &self,
        force: bool,
        model: impl FnOnce() -> EmbedderLoad,
        observer: index_observer::Observer,
    ) -> Result<CommandOutput> {
        index_and_report_observed(
            &Some(self.db_path()),
            &self.opts(force),
            model,
            embedder::EmbedOptions::default(),
            observer,
        )
    }

    fn db(&self) -> Connection {
        open_or_create_db(&self.db_path()).unwrap()
    }

    fn embed_first(&self) {
        self.run(false, mock_loader);
        self.db().assert_count("vec_chunks", 1);
    }

    fn write(&self, name: &str, question: &str) -> PathBuf {
        let file = self.claude.join(name);
        fs::write(&file, question_record(question)).unwrap();
        file
    }

    fn hits(&self, query: &str) -> usize {
        search::search(&self.db(), query, &search::SearchOptions::default())
            .unwrap()
            .len()
    }
}

fn missing_model() -> EmbedderLoad {
    Err(DegradedReason::NotInstalled)
}

#[test]
fn an_unavailable_model_preserves_saved_vectors_and_indexes_new_text() {
    let index = SessionLogs::with_question();
    index.embed_first();
    let saved = embeddings(&index.db());
    let assert_preserved = |outcome: CommandOutput, reason: &str| {
        assert_eq!(
            printed_json_without_stage_timings(&outcome),
            index_report(
                &[("files_deferred", 1), ("sessions_stored", 1)],
                &[reason, ONE_SESSION_PRESERVED_NOTE],
            )
        );
        assert_eq!(
            index
                .db()
                .strings("SELECT text FROM messages WHERE session_id = 's1' ORDER BY rowid"),
            ["quokka rebuild probe"]
        );
        assert_eq!((index.hits("quokka"), index.hits("otter")), (1, 0));
    };
    let failed_probe = index.run(true, || Ok(failing_model()));
    assert_preserved(
        failed_probe,
        "note: embedding model unavailable; results from text search only.",
    );
    assert_eq!(embeddings(&index.db()), saved);
    seed_orphan_vector(&index.db());
    let with_orphan = embeddings(&index.db());
    index.write("s1.jsonl", "otter edit waiting for a model");
    assert_preserved(index.run(false, missing_model), counts::MISSING_MODEL_NOTE);
    assert_eq!(embeddings(&index.db()), with_orphan);

    index.write("s2.jsonl", "platypus newcomer");
    let counts = [
        ONE_SESSION_PARSED_AND_CHUNKED,
        &[("files_deferred", 1), ("sessions_stored", 2)],
    ]
    .concat();
    assert_eq!(
        printed_json_without_stage_timings(&index.run(true, missing_model)),
        index_report(
            &counts,
            &[counts::MISSING_MODEL_NOTE, ONE_SESSION_PRESERVED_NOTE],
        )
    );
    assert_eq!(embeddings(&index.db()), saved);
    assert_eq!((index.hits("quokka"), index.hits("platypus")), (1, 1));
}

#[test]
fn index_reports_failed_inference_keeps_searchable_text_and_retries_only_the_pending_chunk() {
    for (saved, batches, metadata_bytes) in [(0, 1, 96), (128, 2, 6144)] {
        let index = SessionLogs::new("claude", "s1.jsonl");
        let turn = |text| question_record(text) + "\n";
        let pending = "quokka rebuild probe";
        let preceding = "wombat batch";
        let mut log = turn(preceding).repeat(saved);
        log.push_str(&turn(pending));
        fs::write(index.claude.join("s1.jsonl"), log).unwrap();
        let embedder = Arc::new(embedder::MockEmbedder::failing_on([pending]));
        let cli = crate::Cli::try_parse_from([
            "recall",
            "index",
            "--token-budget",
            "2048",
            "--forward-pause-ms",
            "700",
        ])
        .unwrap();
        let Some(crate::Command::Index(options)) = cli.command else {
            unreachable!()
        };
        let failed = index_and_report_observed(
            &Some(index.db_path()),
            &index.opts(false),
            || Ok(embedder.clone()),
            options,
            index_observer::Observer::default(),
        )
        .unwrap();
        let flags = embedder::EmbedOptions {
            token_budget: Some(2048),
            forward_pause: Some(Duration::from_millis(700)),
        };
        assert_eq!(embedder.captured_batch_options(), vec![flags; batches]);
        let saved = saved as u64;
        let bytes = preceding.len() as u64 * saved + pending.len() as u64;
        assert_eq!(
            printed_json_without_stage_timings(&failed),
            single_file_embedding_report(
                true,
                saved,
                1,
                bytes,
                &[
                    ("inference_batches", batches as u64),
                    ("pending_metadata_bytes", metadata_bytes),
                ]
            ),
        );
        index.db().assert_count("vec_chunks", saved as i64);
        assert_eq!(index.hits("quokka"), 1);

        let retried = index.run(false, mock_loader);
        assert_eq!(
            printed_json_without_stage_timings(&retried),
            single_file_embedding_report(false, 1, 0, 20, &[])
        );
        index.db().assert_count("vec_chunks", saved as i64 + 1);
        assert_eq!(index.hits("quokka"), 1);
    }
}

#[test]
fn parse_diagnostics_keep_all_rows_and_notes_when_printable_paths_collide() {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
    let prefix = "界".repeat(240);
    let raw = format!("/logs/\x1b[31mfile\n\t{prefix}");
    let clipped = format!("/logs/file {}", "界".repeat(229));
    let mut diagnostics = Vec::new();
    let mut rows = Vec::new();
    let mut notes = vec![
        counts::invalid_lines_note(&clipped, i64::MAX as u64, 1),
        counts::incomplete_tail_note(&clipped),
    ];
    for (name, label, lines) in [
        (OsStr::new(&raw), clipped.as_str(), [i64::MAX, 1, 1]),
        (OsStr::from_bytes(b"bad-\xff"), "bad-�", [0; 3]),
        (OsStr::from_bytes(b"bad-\xfe"), "bad-�", [0; 3]),
        (OsStr::new("bad-�"), "bad-�", [0; 3]),
        (OsStr::new(&format!("{prefix}a")), &prefix, [0; 3]),
        (OsStr::new(&format!("{prefix}b")), &prefix, [0; 3]),
    ] {
        diagnostics.push(diagnostic(name, parser::Source::Claude, lines, true));
        rows.push(counts::claude_diagnostic(label.as_ref(), lines, true));
        notes.push(counts::read_error_note(label));
    }
    for (count, notes) in [(1, &notes[..3]), (diagnostics.len(), notes.as_slice())] {
        let warnings = report_parse_diagnostics(&diagnostics[..count]);
        assert_eq!(warnings.rows, rows[..count]);
        assert!(warnings.notes.iter().map(|n| &n.text).eq(notes));
        let report = index_output(
            Ok(embedder::EmbedResult::default()),
            IndexWarnings::default(),
            0,
            warnings,
            Value::Null,
        );
        let mut expected = index_report(&[], &notes.iter().map(String::as_str).collect::<Vec<_>>());
        expected["data"]["observations"] = Value::Null;
        expected["data"]["parse_diagnostics"] = rows[..count].into();
        assert_eq!(printed_envelope(&report), expected);
    }
}

#[test]
fn parse_loss_notes_come_after_the_embedding_root_and_preserved_notes_of_the_same_run() {
    let mut index = SessionLogs::with_question();
    index.codex = PathBuf::new();
    let broken = index.write("broken.jsonl", "wombat broken");
    append_log(&broken, "\ninvalid JSON\n");
    let broken = broken.to_str().unwrap();
    let unread_codex_root_note = "codex root could not be fully read; some sessions may be missing from the index. check that the root is an absolute path and check the directory's permissions and access, then re-run `recall index`";
    let parse_loss_note = counts::invalid_lines_note(broken, 1, 0);

    let failed = index.run(false, || {
        Ok(Arc::new(embedder::MockEmbedder::failing_after(1)))
    });

    let failed_note =
        "2 chunk(s) failed to embed (batch inference failed); rerun `recall index` to retry";
    assert_eq!(render_text_notes(&failed), format!("note: {failed_note}\n"));
    let failed = printed_envelope(&failed);
    assert_eq!(failed["data"]["failed_count"], 2);
    let counts = &failed["data"]["observations"]["counts"];
    assert_eq!(counts["pending_body_bytes_peak"], 33);
    assert_eq!(counts["chunks_remaining_snapshot"], 2);
    assert_eq!(
        failed["notes"],
        json!([failed_note, unread_codex_root_note, parse_loss_note])
    );

    index.run(false, mock_loader);
    let rebuilt = index.run(true, missing_model);

    assert!(render_text_notes(&rebuilt).is_empty());
    let rebuilt = printed_envelope(&rebuilt);
    let data = &rebuilt["data"];
    assert_eq!(data["preserved_embedded"], 2);
    assert_eq!(data["observations"]["counts"]["files_deferred"], 2);
    for field in ["parse_diagnostics", "skipped_roots"] {
        assert_eq!(data[field], failed["data"][field], "{field}");
    }
    assert_eq!(data["parse_diagnostics"][0]["file_path"], broken);
    assert_eq!(data["skipped_roots"][0]["preserved_sessions"], 0);
    assert_eq!(
        rebuilt["notes"],
        serde_json::json!([
            counts::MISSING_MODEL_NOTE,
            unread_codex_root_note,
            "preserved embeddings for 2 session(s) the model could not rebuild this run — semantic search for them stays intact; re-run `recall index` once the model can embed again to refresh any that changed",
            parse_loss_note,
        ])
    );
}

#[test]
fn skipped_roots_alone_degrade_a_run_with_a_working_model() {
    let mut index = SessionLogs::with_question();
    index.embed_first();
    index.claude = index.tmp.path().join("absent");
    let out = index.run(false, mock_loader);
    assert!(out.degraded);
    assert_eq!(out.notes.len(), 1);
    assert_eq!(
        out.data["skipped_roots"],
        serde_json::json!([{"source":"claude","reason":"missing_root","preserved_sessions":1}])
    );
    assert_eq!(index.hits("quokka"), 1);
}
