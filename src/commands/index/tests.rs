mod compaction;

use std::fs;
use std::path::Path;

use rusqlite::Connection;

use crate::db::{collect_strings, open_db};
use crate::envelope::render_json_success;
use crate::model::tests::FakeHost;
use crate::output::render_text_notes;
use crate::test_support::{mock_loader, vec_chunk_count};
use crate::{parser, search};

use super::*;

use crate::test_support::counts::{ONE_SESSION_PARSED_AND_CHUNKED, index_counts};

const ONE_SESSION_EMBEDDED: &[(&str, u64)] = &[
    ("chunks_created_committed", 1),
    ("chunks_pending_snapshot", 1),
    ("chunks_saved", 1),
    ("files_discovered", 1),
    ("files_updated", 1),
    ("files_updated_committed", 1),
    ("inference_batches", 1),
    ("inference_chunks", 1),
    ("pending_body_bytes_peak", 20),
    ("pending_metadata_bytes", 96),
    ("pending_page_chunks_peak", 1),
    ("pending_pages", 1),
    ("sessions_chunk_pending", 1),
    ("sessions_chunked_committed", 1),
    ("sessions_stored", 1),
];

const MODEL_NOT_INSTALLED_NOTE: &str =
    "note: embedding model not installed; run `recall model download` to enable semantic search.";
const ONE_SESSION_PRESERVED_NOTE: &str = "preserved embeddings for 1 session(s) the model could not rebuild this run — semantic search for them stays intact; re-run `recall index` once the model can embed again to refresh any that changed";

fn seed_claude_source(claude_dir: &Path) {
    fs::create_dir_all(claude_dir).unwrap();
    fs::write(
            claude_dir.join("s1.jsonl"),
            r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"quokka rebuild probe"},"timestamp":"2026-03-01T00:00:00Z"}"#,
        )
        .unwrap();
}

fn printed_envelope(outcome: &IndexOutcome) -> serde_json::Value {
    serde_json::from_str(&render_json_success(&index_command_output(outcome))).unwrap()
}

fn printed_json_without_stage_timings(outcome: &IndexOutcome) -> serde_json::Value {
    let mut envelope = printed_envelope(outcome);
    envelope["data"]["observations"]
        .as_object_mut()
        .expect("a run prints data.observations as an object")
        .remove("seconds")
        .expect("a run prints data.observations.seconds");
    envelope
}

fn one_embedded_report(counts: &[(&str, u64)]) -> serde_json::Value {
    serde_json::json!({
        "data": {
            "embedded": 1, "failed_count": 0, "observations": {"counts": index_counts(counts)},
            "parse_diagnostics": [], "preserved_embedded": 0, "skipped_roots": [],
        },
        "degraded": false, "notes": [],
    })
}

#[test]
fn index_without_embedding_flags_uses_default_options_and_reports_the_saved_chunk() {
    let index = SessionIndex::new();
    fs::create_dir(&index.codex).unwrap();
    let embedder = Arc::new(embedder::MockEmbedder::new());
    let outcome = index_and_report_observed(
        &Some(index.db_path()),
        &index.opts(false),
        || Ok(embedder.clone()),
        embed_options_from_flags(None, None),
        &index_observer::Observer::stderr(),
    )
    .unwrap();
    assert_eq!(
        embedder.captured_batch_options(),
        [embedder::EmbedOptions::default()]
    );
    assert_eq!(
        printed_json_without_stage_timings(&outcome),
        one_embedded_report(ONE_SESSION_EMBEDDED)
    );
}

#[test]
fn rebuild_with_the_model_embeds_the_session_again_and_keeps_it_searchable() {
    let index = SessionIndex::new();
    index.embed_first();
    let rebuilt = index.run(true, mock_loader);
    assert_eq!(
        printed_json_without_stage_timings(&rebuilt),
        one_embedded_report(ONE_SESSION_EMBEDDED)
    );
    assert_eq!(vec_chunk_count(&index.db()), 1);
    assert_eq!(index.hits("quokka"), 1);
}

fn write_backfill_session(dir: &Path, file: &str, user_text: &str, edit_path: &str) -> PathBuf {
    fs::create_dir_all(dir).unwrap();
    let user = serde_json::json!({
        "type": "user",
        "cwd": "/proj",
        "message": {"role": "user", "content": user_text},
        "timestamp": "2026-03-01T00:00:00Z"
    });
    let assistant = serde_json::json!({
        "type": "assistant",
        "cwd": "/proj",
        "message": {"role": "assistant", "content": [
            {"type": "text", "text": "editing"},
            {"type": "tool_use", "id": "t1", "name": "Edit",
             "input": {"file_path": edit_path, "old_string": "x", "new_string": "y"}}
        ]},
        "timestamp": "2026-03-01T00:00:01Z"
    });
    let full = dir.join(file);
    fs::write(
        &full,
        format!(
            "{}\n{}",
            serde_json::to_string(&user).unwrap(),
            serde_json::to_string(&assistant).unwrap()
        ),
    )
    .unwrap();
    full
}

fn collect_i64(conn: &Connection, sql: &str) -> Vec<i64> {
    let mut stmt = conn.prepare(sql).unwrap();
    let rows = stmt.query_map([], |r| r.get::<_, i64>(0)).unwrap();
    rows.map(Result::unwrap).collect()
}

fn body_snapshot(conn: &Connection) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    (
        collect_i64(conn, "SELECT rowid FROM messages ORDER BY rowid"),
        collect_i64(conn, "SELECT id FROM qa_chunks ORDER BY id"),
        collect_i64(conn, "SELECT chunk_id FROM vec_chunks ORDER BY chunk_id"),
    )
}

fn reset_to_legacy_state(conn: &Connection) {
    conn.execute("UPDATE sessions SET files_scanned = NULL", [])
        .unwrap();
    conn.execute("DELETE FROM session_files", []).unwrap();
}

#[test]
fn legacy_file_backfill_records_touched_files_and_parse_loss_without_changing_messages_chunks_or_embeddings()
 {
    let index = SessionIndex::empty();
    let partial = write_backfill_session(
        &index.claude,
        "a.jsonl",
        "session a probe",
        "/proj/marker_a.rs",
    );
    write_backfill_session(
        &index.claude,
        "b.jsonl",
        "session b probe",
        "/proj/marker_b.rs",
    );

    let body = fs::read_to_string(&partial).unwrap();
    fs::write(&partial, format!("{body}\ninvalid JSON\n")).unwrap();

    index.run(false, mock_loader);
    {
        let conn = index.db();
        reset_to_legacy_state(&conn);
        conn.execute("DELETE FROM parse_diagnostics", []).unwrap();
        assert_eq!(
            body_snapshot(&conn),
            (vec![1, 2, 3, 4], vec![1, 2], vec![1, 2]),
            "precondition: the legacy DB holds two messages, one chunk and one vector per session"
        );
    }

    let outcome = index.run(false, mock_loader);

    let partial = partial.to_str().unwrap();
    assert_eq!(
        printed_json_without_stage_timings(&outcome),
        serde_json::json!({
            "data": {
                "embedded": 0,
                "failed_count": 0,
                "observations": {
                    "counts": index_counts(&[
                        ("files_discovered", 2),
                        ("files_unchanged", 2),
                        ("pending_body_bytes_peak", 0),
                        ("pending_metadata_bytes", 0),
                        ("pending_page_chunks_peak", 0),
                        ("pending_pages", 0),
                        ("sessions_stored", 2),
                    ]),
                },
                "parse_diagnostics": [{
                    "file_path": partial,
                    "incomplete_tail_lines": 0,
                    "invalid_json_lines": 1,
                    "invalid_utf8_lines": 0,
                    "read_error": false,
                    "source": "claude",
                }],
                "preserved_embedded": 0,
                "skipped_roots": [],
            },
            "degraded": true,
            "notes": [format!(
                "{partial}: skipped 1 invalid JSON line(s) and 0 invalid UTF-8 line(s); repair the source file, then rerun `recall index` (use `recall rebuild` if size and mtime are unchanged)"
            )],
        })
    );
    let conn = index.db();
    assert_eq!(
        body_snapshot(&conn),
        (vec![1, 2, 3, 4], vec![1, 2], vec![1, 2]),
        "backfill must not change messages / qa_chunks / vec_chunks row counts or id sets"
    );
    assert_eq!(
        collect_strings(&conn, "SELECT path FROM session_files ORDER BY path"),
        vec![
            "/proj/marker_a.rs".to_owned(),
            "/proj/marker_b.rs".to_owned(),
        ],
        "the backfill must fill session_files from the write-target tool_use paths"
    );
}

#[test]
fn an_index_run_that_backfills_a_legacy_index_logs_how_many_sessions_each_backfill_updated() {
    use std::sync::Mutex;
    use tracing::subscriber::with_default;

    let index = SessionIndex::empty();
    write_backfill_session(&index.claude, "a.jsonl", "session a probe", "/proj/a.rs");
    write_backfill_session(&index.claude, "b.jsonl", "session b probe", "/proj/b.rs");
    index.run(false, mock_loader);
    {
        let conn = index.db();
        reset_to_legacy_state(&conn);
        conn.execute(
            "UPDATE qa_chunks SET src_rowid_lo = NULL, src_rowid_hi = NULL",
            [],
        )
        .unwrap();
    }
    let log = index.root.path().join("log");
    let subscriber = tracing_subscriber::fmt()
        .with_env_filter("recall::indexer=debug")
        .with_writer(Mutex::new(fs::File::create(&log).unwrap()))
        .with_ansi(false)
        .without_time()
        .finish();

    with_default(subscriber, || {
        index.run(false, mock_loader);
    });

    let log = fs::read_to_string(&log).unwrap();
    assert_eq!(
        log.lines()
            .filter(|line| line.contains("legacy"))
            .collect::<Vec<_>>(),
        [
            "DEBUG recall::indexer: linked legacy chunks to rowid ranges sessions=2",
            "DEBUG recall::indexer: recorded scanned files for legacy sessions sessions=2",
        ]
    );
}

struct SessionIndex {
    root: tempfile::TempDir,
    claude: PathBuf,
    codex: PathBuf,
}

impl SessionIndex {
    fn empty() -> Self {
        let root = tempfile::tempdir().unwrap();
        Self {
            claude: root.path().join("claude"),
            codex: root.path().join("no_codex"),
            root,
        }
    }

    fn new() -> Self {
        let index = Self::empty();
        seed_claude_source(&index.claude);
        index
    }

    fn db_path(&self) -> PathBuf {
        self.root.path().join("recall.db")
    }

    fn opts(&self, force: bool) -> indexer::IndexOptions<'_> {
        indexer::IndexOptions {
            force,
            ..indexer::IndexOptions::incremental(&self.claude, &self.codex)
        }
    }

    fn run(
        &self,
        force: bool,
        model: impl FnOnce() -> Result<Arc<dyn Embed>, DegradedReason>,
    ) -> IndexOutcome {
        index_and_report_with(&Some(self.db_path()), &self.opts(force), model).unwrap()
    }

    fn db(&self) -> Connection {
        open_or_create_db(&self.db_path()).unwrap()
    }

    fn embed_first(&self) {
        self.run(false, mock_loader);
        assert_eq!(vec_chunk_count(&self.db()), 1);
    }

    fn write(&self, name: &str, question: &str) {
        let body = serde_json::json!({"type":"user","cwd":"/proj",
            "message":{"role":"user","content":question},"timestamp":"2026-03-01T00:00:00Z"});
        fs::write(self.claude.join(name), body.to_string()).unwrap();
    }

    fn hits(&self, query: &str) -> usize {
        search::search(&self.db(), query, &search::SearchOptions::default())
            .unwrap()
            .len()
    }
}

fn missing_model() -> Result<Arc<dyn Embed>, DegradedReason> {
    Err(DegradedReason::NotInstalled)
}

fn assert_degraded_index(
    outcome: &IndexOutcome,
    counts: &[(&str, u64)],
    preserved: u64,
    skipped_roots: &serde_json::Value,
    notes: &[&str],
) {
    assert_eq!(
        printed_json_without_stage_timings(outcome),
        serde_json::json!({
            "data": {
                "embedded": 0, "failed_count": 0,
                "observations": { "counts": index_counts(counts) },
                "parse_diagnostics": [], "preserved_embedded": preserved, "skipped_roots": skipped_roots,
            },
            "degraded": true, "notes": notes,
        })
    );
}

const ONE_EMBEDDED_SESSION_DEFERRED: &[(&str, u64)] = &[
    ("files_deferred", 1),
    ("files_discovered", 1),
    ("sessions_stored", 1),
];

#[test]
fn index_without_the_model_stores_the_session_for_text_search_and_reports_its_chunk_unattempted() {
    let index = SessionIndex::new();
    assert_degraded_index(
        &index.run(false, missing_model),
        ONE_SESSION_PARSED_AND_CHUNKED,
        0,
        &serde_json::json!([]),
        &[MODEL_NOT_INSTALLED_NOTE],
    );
    assert_eq!(index.hits("quokka"), 1);
}

#[test]
fn index_without_the_model_keeps_the_embeddings_of_a_changed_session_and_reports_them_preserved() {
    let index = SessionIndex::new();
    index.embed_first();
    index.write(
        "s1.jsonl",
        "quokka rebuild probe, edited after it was embedded",
    );
    assert_degraded_index(
        &index.run(false, missing_model),
        ONE_EMBEDDED_SESSION_DEFERRED,
        1,
        &serde_json::json!([]),
        &[MODEL_NOT_INSTALLED_NOTE, ONE_SESSION_PRESERVED_NOTE],
    );
    assert_eq!(vec_chunk_count(&index.db()), 1);
}

#[test]
fn rebuild_whose_model_fails_its_probe_keeps_the_stored_embeddings() {
    let index = SessionIndex::new();
    index.embed_first();
    let outcome = index.run(true, || {
        Ok(Arc::new(embedder::MockEmbedder::failing_after(0)))
    });
    assert_degraded_index(
        &outcome,
        ONE_EMBEDDED_SESSION_DEFERRED,
        1,
        &serde_json::json!([]),
        &[
            "note: embedding model unavailable; results from text search only.",
            ONE_SESSION_PRESERVED_NOTE,
        ],
    );
    assert_eq!(vec_chunk_count(&index.db()), 1);
}

fn assert_rebuild_removes_orphan(model: fn() -> Result<Arc<dyn Embed>, DegradedReason>) {
    let index = SessionIndex::new();
    index.embed_first();
    const ORPHAN_ID: i64 = 9_999_999;
    let orphan = embedder::MockEmbedder::deterministic_vector("orphan");
    index
        .db()
        .execute(
            "INSERT INTO vec_chunks (embedding, chunk_id, sub_idx) VALUES (vec_int8(?1), ?2, 0)",
            rusqlite::params![embedder::quantize_int8(&orphan), ORPHAN_ID],
        )
        .unwrap();
    index.run(true, model);
    let conn = index.db();
    let remaining: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM vec_chunks WHERE chunk_id = ?1",
            [ORPHAN_ID],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(remaining, 0);
    assert_eq!(vec_chunk_count(&conn), 1);
}

#[test]
fn model_present_rebuild_heals_orphan_vec_rows() {
    assert_rebuild_removes_orphan(mock_loader);
}

#[test]
fn model_absent_rebuild_heals_orphan_and_preserves_embeddings() {
    assert_rebuild_removes_orphan(missing_model);
}

#[test]
fn rebuild_without_the_model_keeps_the_embedded_session_and_indexes_a_new_one_for_text_search() {
    let index = SessionIndex::new();
    index.embed_first();
    index.write("s2.jsonl", "platypus newcomer");
    assert_degraded_index(
        &index.run(true, missing_model),
        &[
            ("chunks_created_committed", 1),
            ("chunks_pending_snapshot", 1),
            ("chunks_remaining_snapshot", 1),
            ("chunks_unattempted", 1),
            ("files_deferred", 1),
            ("files_discovered", 2),
            ("files_updated", 1),
            ("files_updated_committed", 1),
            ("sessions_chunk_pending", 1),
            ("sessions_chunked_committed", 1),
            ("sessions_stored", 2),
        ],
        1,
        &serde_json::json!([]),
        &[MODEL_NOT_INSTALLED_NOTE, ONE_SESSION_PRESERVED_NOTE],
    );
    assert_eq!(vec_chunk_count(&index.db()), 1);
    assert_eq!(index.hits("platypus"), 1);
}

#[test]
fn model_absent_rebuild_reindexes_cached_session_without_embeddings() {
    let index = SessionIndex::new();
    index.write("s1.jsonl", "alphaword original");
    index.run(false, missing_model);
    assert_eq!(vec_chunk_count(&index.db()), 0);
    index.write("s1.jsonl", "betaword replaced");
    assert_degraded_index(
        &index.run(true, missing_model),
        ONE_SESSION_PARSED_AND_CHUNKED,
        0,
        &serde_json::json!([]),
        &[MODEL_NOT_INSTALLED_NOTE],
    );
    assert_eq!(index.hits("betaword"), 1);
    assert_eq!(index.hits("alphaword"), 0);
}

#[test]
fn index_whose_embedding_batch_fails_reports_the_failed_chunks_and_embeds_them_on_the_next_run() {
    let index = SessionIndex::new();
    let failed = index.run(false, || {
        Ok(Arc::new(embedder::MockEmbedder::failing_after(1)))
    });
    let mut expected = one_embedded_report(ONE_SESSION_EMBEDDED);
    let counts = &mut expected["data"]["observations"]["counts"];
    counts["chunks_saved"] = 0.into();
    counts["chunks_failed"] = 1.into();
    counts["chunks_remaining_snapshot"] = 1.into();
    expected["data"]["embedded"] = 0.into();
    expected["data"]["failed_count"] = 1.into();
    expected["degraded"] = true.into();
    expected["notes"] = serde_json::json!([
        "1 chunk(s) failed to embed (batch inference failed); rerun `recall index` to retry"
    ]);
    assert_eq!(printed_json_without_stage_timings(&failed), expected);
    // Text search is already usable when inference fails.
    assert_eq!(index.hits("quokka"), 1);
    assert_eq!(vec_chunk_count(&index.db()), 0);

    let retried = index.run(false, mock_loader);
    assert_eq!(
        printed_json_without_stage_timings(&retried),
        one_embedded_report(&[
            ("chunks_pending_snapshot", 1),
            ("chunks_saved", 1),
            ("files_discovered", 1),
            ("files_unchanged", 1),
            ("inference_batches", 1),
            ("inference_chunks", 1),
            ("pending_body_bytes_peak", 20),
            ("pending_metadata_bytes", 96),
            ("pending_page_chunks_peak", 1),
            ("pending_pages", 1),
            ("sessions_stored", 1),
        ])
    );
    assert_eq!(vec_chunk_count(&index.db()), 1);
    assert_eq!(index.hits("quokka"), 1);
}

fn user_turn_line(text: &str) -> String {
    let turn = serde_json::json!({
        "type": "user",
        "cwd": "/proj",
        "message": {"role": "user", "content": text},
        "timestamp": "2026-03-01T00:00:00Z"
    });
    format!("{turn}\n")
}

#[test]
fn index_whose_second_embedding_batch_fails_keeps_the_first_batch_and_hands_the_flags_to_both_batches()
 {
    let src = tempfile::TempDir::new().unwrap();
    let claude_dir = src.path().join("claude");
    let codex_dir = src.path().join("no_codex");
    fs::create_dir_all(&claude_dir).unwrap();
    let longest_turn_embedded_alone_in_the_last_batch = "wombat batch, the longest turn";
    fs::write(
        claude_dir.join("s1.jsonl"),
        format!(
            "{}{}",
            user_turn_line("wombat batch").repeat(128),
            user_turn_line(longest_turn_embedded_alone_in_the_last_batch)
        ),
    )
    .unwrap();

    let db_dir = tempfile::TempDir::new().unwrap();
    let db_path = db_dir.path().join("recall.db");
    let opts = indexer::IndexOptions::incremental(&claude_dir, &codex_dir);
    let embedder = Arc::new(embedder::MockEmbedder::failing_on_text(
        longest_turn_embedded_alone_in_the_last_batch,
    ));

    let outcome = index_and_report_observed(
        &Some(db_path),
        &opts,
        || Ok(embedder.clone()),
        embed_options_from_flags(Some(2048), Some(700)),
        &index_observer::Observer::stderr(),
    )
    .unwrap();

    assert_eq!(
        printed_json_without_stage_timings(&outcome),
        serde_json::json!({
            "data": {
                "embedded": 128,
                "failed_count": 1,
                "observations": {
                    "counts": index_counts(&[
                        ("chunks_created_committed", 129),
                        ("chunks_failed", 1),
                        ("chunks_pending_snapshot", 129),
                        ("chunks_remaining_snapshot", 1),
                        ("chunks_saved", 128),
                        ("files_discovered", 1),
                        ("files_updated", 1),
                        ("files_updated_committed", 1),
                        ("inference_batches", 2),
                        ("inference_chunks", 129),
                        ("pending_body_bytes_peak", 1566),
                        ("pending_metadata_bytes", 6144),
                        ("pending_page_chunks_peak", 129),
                        ("pending_pages", 1),
                        ("sessions_chunk_pending", 1),
                        ("sessions_chunked_committed", 1),
                        ("sessions_stored", 1),
                    ]),
                },
                "parse_diagnostics": [],
                "preserved_embedded": 0,
                "skipped_roots": [],
            },
            "degraded": true,
            "notes": [
                "1 chunk(s) failed to embed (batch inference failed); rerun `recall index` to retry",
            ],
        })
    );
    let flags = embedder::EmbedOptions {
        token_budget: Some(2048),
        forward_pause: Some(Duration::from_millis(700)),
    };
    assert_eq!(
        embedder.captured_batch_options(),
        vec![flags, flags],
        "--token-budget 2048 --forward-pause-ms 700 reach both the saved and the failed batch"
    );
}

#[test]
fn lone_parse_diagnostic_degrades_and_prints_a_240_character_path_without_control_characters() {
    let outcome = IndexOutcome {
        parse_diagnostics: vec![indexer::FileParseDiagnostics {
            file_path: format!("/logs/\x1b[31mfile\n\t{}", "界".repeat(300)).into(),
            source: parser::Source::Claude,
            lines: parser::LineDiagnostics {
                invalid_json_lines: 2,
                invalid_utf8_lines: 1,
                incomplete_tail_lines: 1,
            },
            read_error: true,
        }],
        ..IndexOutcome::default()
    };

    let path = format!("/logs/file {}", "界".repeat(229));
    assert_eq!(
        printed_envelope(&outcome),
        serde_json::json!({
            "data": {
                "embedded": 0,
                "failed_count": 0,
                "observations": null,
                "parse_diagnostics": [{
                    "file_path": path,
                    "incomplete_tail_lines": 1,
                    "invalid_json_lines": 2,
                    "invalid_utf8_lines": 1,
                    "read_error": true,
                    "source": "claude",
                }],
                "preserved_embedded": 0,
                "skipped_roots": [],
            },
            "degraded": true,
            "notes": [
                format!("{path}: skipped 2 invalid JSON line(s) and 1 invalid UTF-8 line(s); repair the source file, then rerun `recall index` (use `recall rebuild` if size and mtime are unchanged)"),
                format!("{path}: 1 incomplete final line(s), possibly still being written; wait for the next append, then rerun `recall index`; if the writer has stopped, repair the source file"),
                format!("{path}: 1 file could not be read; check file access and UTF-8 path encoding, then rerun `recall index`; existing indexed data was retained"),
            ],
        })
    );
}

#[test]
fn parse_loss_notes_come_after_the_embedding_root_and_preserved_notes_of_the_same_run() {
    let src = tempfile::TempDir::new().unwrap();
    let claude_dir = src.path().join("claude");
    seed_claude_source(&claude_dir);
    let broken = claude_dir.join("broken.jsonl");
    fs::write(
        &broken,
        "{\"type\":\"user\",\"cwd\":\"/proj\",\"message\":{\"role\":\"user\",\"content\":\"wombat broken\"},\"timestamp\":\"2026-03-01T00:00:00Z\"}\ninvalid JSON\n",
    )
    .unwrap();

    let db_dir = tempfile::TempDir::new().unwrap();
    let db_path = db_dir.path().join("recall.db");

    let empty_root_that_is_not_an_absolute_path = Path::new("");
    let opts =
        indexer::IndexOptions::incremental(&claude_dir, empty_root_that_is_not_an_absolute_path);
    let rebuild_opts = indexer::IndexOptions {
        force: true,
        ..opts
    };
    let broken = broken.to_str().unwrap();
    let unread_codex_root_note = "codex root could not be fully read; some sessions may be missing from the index. check that the root is an absolute path and check the directory's permissions and access, then re-run `recall index`";
    let parse_loss_note = format!(
        "{broken}: skipped 1 invalid JSON line(s) and 0 invalid UTF-8 line(s); repair the source file, then rerun `recall index` (use `recall rebuild` if size and mtime are unchanged)"
    );

    let failed = index_and_report_with(&Some(db_path.clone()), &opts, || {
        Ok(Arc::new(embedder::MockEmbedder::failing_after(1)) as Arc<dyn Embed>)
    })
    .unwrap();

    let failed = printed_envelope(&failed);
    assert_eq!(failed["data"]["failed_count"], 2);
    let counts = &failed["data"]["observations"]["counts"];
    assert_eq!(counts["pending_body_bytes_peak"], 33);
    assert_eq!(counts["chunks_remaining_snapshot"], 2);
    assert_eq!(
        failed["notes"],
        serde_json::json!([
            "2 chunk(s) failed to embed (batch inference failed); rerun `recall index` to retry",
            unread_codex_root_note,
            parse_loss_note,
        ])
    );

    index_and_report_with(&Some(db_path.clone()), &opts, mock_loader).unwrap();
    let rebuilt = index_and_report_with(&Some(db_path.clone()), &rebuild_opts, || {
        Err(DegradedReason::NotInstalled)
    })
    .unwrap();

    let rebuilt = printed_envelope(&rebuilt);
    assert_eq!(rebuilt["data"]["preserved_embedded"], 2);
    assert_eq!(
        rebuilt["data"]["observations"]["counts"]["files_deferred"],
        2
    );
    assert_eq!(
        rebuilt["data"]["parse_diagnostics"],
        failed["data"]["parse_diagnostics"]
    );
    assert_eq!(rebuilt["data"]["parse_diagnostics"][0]["file_path"], broken);
    assert_eq!(
        rebuilt["data"]["skipped_roots"],
        failed["data"]["skipped_roots"]
    );
    assert_eq!(rebuilt["data"]["skipped_roots"][0]["preserved_sessions"], 0);
    assert_eq!(
        rebuilt["notes"],
        serde_json::json!([
            MODEL_NOT_INSTALLED_NOTE,
            unread_codex_root_note,
            "preserved embeddings for 2 session(s) the model could not rebuild this run — semantic search for them stays intact; re-run `recall index` once the model can embed again to refresh any that changed",
            parse_loss_note,
        ])
    );
}

#[test]
fn skipped_roots_alone_degrade_a_run_with_a_working_model() {
    let mut index = SessionIndex::new();
    index.embed_first();
    index.claude = index.root.path().join("absent");
    let outcome = index.run(false, mock_loader);
    let out = index_command_output(&outcome);
    assert!(out.degraded);
    assert_eq!(out.notes.len(), 1);
    assert_eq!(
        out.data["skipped_roots"],
        serde_json::json!([{"source":"claude","reason":"missing_root","preserved_sessions":1}])
    );
    assert_eq!(index.hits("quokka"), 1);
}

#[test]
fn index_still_starts_the_probe_in_an_environment_search_has_recorded() {
    let dir = tempfile::TempDir::new().unwrap();
    let records_dir = dir.path().join("probe");
    let host = FakeHost::healthy();
    let first_search = host.serve(dir.path(), &records_dir, |model_host| {
        model_host.load_for_search()
    });
    let second_search = host.serve(dir.path(), &records_dir, |model_host| {
        model_host.load_for_search()
    });
    assert!(first_search.is_ok());
    assert!(second_search.is_ok());
    assert_eq!(host.probes.get(), 1, "the second search skipped the probe");

    let loaded = host.serve(dir.path(), &records_dir, index_embedder);

    assert!(loaded.is_ok());
    assert_eq!(
        host.probes.get(),
        2,
        "index and rebuild run the probe every time"
    );
}

#[test]
fn a_text_index_run_adds_only_the_embed_failure_note_to_the_lines_it_already_printed() {
    let printed = IndexOutcome {
        embed: EmbedPass::Deferred(Some("note: embedding model not installed".to_owned())),
        skipped_roots: vec![indexer::SkippedRoot {
            source: parser::Source::Codex,
            preserved_sessions: 2,
            reason: indexer::SkippedReason::IncompleteEnumeration,
        }],
        preserved_embedded: 1,
        parse_diagnostics: vec![indexer::FileParseDiagnostics {
            file_path: "/logs/s1.jsonl".into(),
            source: parser::Source::Claude,
            lines: parser::LineDiagnostics {
                invalid_json_lines: 1,
                invalid_utf8_lines: 0,
                incomplete_tail_lines: 0,
            },
            read_error: false,
        }],
        ..IndexOutcome::default()
    };
    let failed = IndexOutcome {
        embed: EmbedPass::Ran(embedder::EmbedResult {
            embedded: 0,
            failed_count: 2,
        }),
        ..IndexOutcome::default()
    };

    assert_eq!(
        (
            render_text_notes(&index_command_output(&printed)),
            render_text_notes(&index_command_output(&failed))
        ),
        (
            String::new(),
            "note: 2 chunk(s) failed to embed (batch inference failed); rerun `recall index` to retry\n"
                .to_owned()
        ),
        "index_and_report prints every other note itself; the embed failure reaches stderr only as a tracing line without the remedy"
    );
}
