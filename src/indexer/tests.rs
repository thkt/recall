mod archive;
mod chunk_states;
mod refresh;
mod reuse;
use super::*;
use crate::classify::reclassify_sessions;
use crate::db::{embeddings, open_db, read_tuples, setup_test_db};
use crate::embedder::{MockEmbedder, embed_pending};
use crate::error::error_envelope;
use crate::index_observer::{recording, stable_lines};
use crate::test_support::{
    SessionLogs, TestSql as _, append_log,
    counts::{FILE_OUTCOMES, completed_counts},
    diagnostic,
    permissions::temporary_mode,
    rewrite_with_mtime, seed_text_vector, stored_session_rows,
};
use rusqlite::types::Type;
use std::ffi::OsString;
use std::process::ExitCode;
use std::time::{Duration, SystemTime};
use tempfile::TempDir;

struct IndexedPass {
    scan: IndexStats,
    counts: serde_json::Value,
}

impl IndexStats {
    #[track_caller]
    fn assert_skipped(&self, expected: &[(Source, SkippedReason, usize)]) {
        let actual: Vec<_> = self
            .skipped_roots
            .iter()
            .map(|s| (s.source, s.reason, s.preserved_sessions))
            .collect();
        assert_eq!(actual, expected);
    }

    #[track_caller]
    fn assert_sessions(&self, indexed: usize, preserved: usize, stored: usize) {
        assert_eq!(self.indexed, indexed, "indexed sessions");
        assert_eq!(self.preserved_embedded, preserved, "preserved embeddings");
        assert_eq!(self.total_sessions, stored, "stored sessions");
    }
}

impl IndexOptions {
    pub(crate) fn for_roots(claude_dir: &Path, codex_dir: &Path, force: bool) -> Self {
        Self {
            force,
            claude_dir: claude_dir.into(),
            codex_dir: codex_dir.into(),
            codex_archived_dir: None,
        }
    }

    #[track_caller]
    pub(crate) fn scan(&self, conn: &mut Connection, embed_capable: bool) -> IndexStats {
        index_from_dirs_observed(conn, self, || embed_capable, &Observer::default()).unwrap()
    }

    fn scan_and_chunk(&self, conn: &mut Connection, embed_capable: bool) -> IndexedPass {
        let observer = Observer::default();
        let scan = index_from_dirs_observed(conn, self, || embed_capable, &observer).unwrap();
        index_chunks_observed(conn, &observer).unwrap();
        IndexedPass {
            scan,
            counts: observer.snapshot()["counts"].take(),
        }
    }

    #[track_caller]
    fn assert_scan_counts(&self, conn: &mut Connection, model: bool, expected: &[(&str, u64)]) {
        let pass = self.scan_and_chunk(conn, model);
        assert_eq!(
            pass.counts,
            completed_counts(expected, false),
            "{expected:?}"
        );
    }
}

const FRESHNESS_QUESTION: &str = concat!(
    r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"original question"}}"#,
    "\n",
);
const FRESHNESS_ANSWER: &str = concat!(
    r#"{"type":"assistant","message":{"role":"assistant","content":"appended answer"}}"#,
    "\n",
);

const CLAUDE_METADATA_ONLY: &str = r#"{"type":"system","cwd":"/proj"}"#;
const CODEX_QUESTION: &str = concat!(
    r#"{"type":"response_item","payload":{"role":"user","content":"original question"}}"#,
    "\n",
);
const CODEX_ANSWER: &str = concat!(
    r#"{"type":"response_item","payload":{"role":"assistant","content":"appended answer"}}"#,
    "\n",
);
const CODEX_METADATA_ONLY: &str = r#"{"type":"session_meta","payload":{"cwd":"/proj"}}"#;

fn embed_test_chunks(conn: &mut Connection) -> usize {
    embed_pending(conn, &MockEmbedder::new()).unwrap().embedded
}

const VECTOR_CONTENTS: &str = "SELECT json_array(c.content, hex(v.embedding)) FROM qa_chunks c JOIN vec_chunks v ON c.id = v.rowid ORDER BY c.content, hex(v.embedding)";
const VECTOR_IDENTITIES: &str = "SELECT json_array(c.id, c.generation, c.content, c.embedded, hex(v.embedding)) FROM qa_chunks c JOIN vec_chunks v ON c.id = v.rowid ORDER BY c.id";
const EMBEDDED_CONTENTS: &str =
    "SELECT c.content FROM qa_chunks c JOIN vec_chunks v ON c.id = v.rowid ORDER BY c.id";
const CHUNK_RANGES: &str =
    "SELECT json_array(content, src_rowid_lo, src_rowid_hi) FROM qa_chunks ORDER BY src_rowid_lo";
const SESSION_IDS: &str = "SELECT session_id FROM sessions ORDER BY session_id";
const MESSAGE_TEXT: &str = "SELECT text FROM messages ORDER BY rowid";
const CHUNK_CONTENT: &str = "SELECT content FROM qa_chunks";
const MESSAGES_BY_SESSION: &str =
    "SELECT json_array(session_id, text) FROM messages ORDER BY session_id, rowid";

#[test]
fn a_new_session_replaces_orphan_chunks_and_files_but_leaves_messages_outside_its_range() {
    let (log, mut conn) = SessionLogs::with_index("claude", "s1.jsonl");
    conn.seed_message("s1", "user", "orphan message");
    conn.seed_chunk(1, "orphan chunk");
    seed_text_vector(&conn, 1, "orphan chunk");
    conn.seed_session_file("s1", "/orphan");
    fs::write(&log.file, FRESHNESS_QUESTION).unwrap();
    log.opts(false).scan(&mut conn, true);
    conn.assert_strings(MESSAGE_TEXT, &["orphan message", "original question"]);
    conn.assert_strings(
        "SELECT json_array(message_rowid_lo,message_rowid_hi) FROM sessions",
        &["[2,2]"],
    );
    assert!(conn.strings(CHUNK_CONTENT).is_empty());
    assert!(embeddings(&conn).is_empty());
    assert!(conn.strings("SELECT path FROM session_files").is_empty());
    conn.seed_session("unbounded");
    conn.seed_message("unbounded", "user", "another question");
    assert_chunk_pass(&mut conn, 2, 0, 2);
    conn.assert_strings(CHUNK_CONTENT, &["original question", "another question"]);
}

#[test]
fn message_ranges_cover_the_allocated_ids_when_the_largest_rowid_is_occupied() {
    let (log, mut db) = SessionLogs::with_index("claude", "new.jsonl");
    db.run(
        "INSERT INTO messages(rowid, session_id, role, text) VALUES (?, 'other', 'user', 'kept')",
        [i64::MAX],
    );
    write_conversation(&log.file, &["first", "second", "third", "fourth"]);
    assert_eq!(log.opts(false).scan(&mut db, true).indexed, 1);
    db.assert_strings(
        "SELECT json_array(count(*), s.message_rowid_lo = min(m.rowid), s.message_rowid_hi = max(m.rowid),
                           max(m.rowid) < 9223372036854775807)
         FROM sessions s JOIN messages m USING(session_id) WHERE s.session_id = 'new'",
        &["[4,1,1,1]"],
    );
    db.assert_count(
        "messages WHERE session_id = 'other' AND rowid = 9223372036854775807",
        1,
    );
}

#[test]
fn reindex_deletes_owned_messages_in_a_complete_range_or_all_if_incomplete() {
    for (lo, hi, keep_outside) in [
        (Some(0), Some(3), true),
        (Some(0), None, false),
        (None, Some(3), false),
        (None, None, false),
    ] {
        let (log, mut conn) = SessionLogs::with_index("claude", "s.jsonl");
        fs::write(&log.file, FRESHNESS_QUESTION).unwrap();
        write_conversation(&log.claude.join("t.jsonl"), &["other question"]);
        log.opts(false).scan_and_chunk(&mut conn, true);
        conn.batch(
            "INSERT INTO messages(rowid, session_id, role, text) VALUES
             (-1, 's', 'user', 'outside low'), (0, 's', 'user', 'lower bound'),
             (3, 's', 'user', 'upper bound'), (4, 's', 'user', 'outside high')",
        );
        conn.set_message_range("s", lo, hi);
        fs::write(&log.file, format!("{FRESHNESS_QUESTION}{FRESHNESS_ANSWER}")).unwrap();
        assert_eq!(log.opts(false).scan(&mut conn, true).indexed, 1);

        let expected = [
            r#"["s","outside low"]"#,
            r#"["s","outside high"]"#,
            r#"["s","original question"]"#,
            r#"["s","appended answer"]"#,
            r#"["t","other question"]"#,
        ];
        conn.assert_strings(
            MESSAGES_BY_SESSION,
            if keep_outside {
                &expected
            } else {
                &expected[2..]
            },
        );
        let current_ranges = conn.strings(
            "SELECT json_array(s.session_id, s.message_rowid_lo = min(m.rowid)
                                             AND s.message_rowid_hi = max(m.rowid))
             FROM sessions s JOIN messages m ON m.session_id = s.session_id
             WHERE m.text NOT IN ('outside low', 'outside high')
             GROUP BY s.session_id ORDER BY s.session_id",
        );
        assert_eq!(current_ranges, [r#"["s",1]"#, r#"["t",1]"#]);
    }
}

const SESSION_A_LOG: &str = concat!(
    r#"{"type":"session_meta","payload":{"id":"session-a","source":"exec"}}"#,
    "\n",
    r#"{"type":"response_item","payload":{"role":"user","content":"original question"}}"#,
);

fn in_index_transaction<T>(conn: &mut Connection, run: impl FnOnce(&IndexContext) -> T) -> T {
    let existing = load_existing_sessions(conn).unwrap();
    let tx = conn.transaction().unwrap();
    let result = run(&IndexContext {
        tx: &tx,
        existing: &existing,
        force: false,
        embed_capable: true,
    });
    tx.commit().unwrap();
    result
}

#[test]
fn changing_a_log_around_parsing_retries_then_keeps_the_stable_stored_rows() {
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum When {
        BeforeRead,
        AfterRead,
        BeforeCommit,
    }
    use When::*;
    let original = concat!(
        r#"{"type":"user","cwd":"/proj","message":{"content":"original question"},"timestamp":"2026-03-01T00:00:00Z"}"#,
        "\n",
    );
    let appended = format!("{original}{FRESHNESS_ANSWER}");
    let revised = original.replace("original question", "modified question");
    assert_eq!(revised.len(), original.len());
    let t0 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    let t1 = t0 + Duration::from_micros(500);
    let conversation = &["original question", "appended answer"][..];
    for (when, body, mtime, expected) in [
        (BeforeRead, appended.as_str(), t0, conversation),
        (AfterRead, appended.as_str(), t0, conversation),
        (BeforeCommit, appended.as_str(), t0, conversation),
        (AfterRead, revised.as_str(), t1, &["modified question"]),
    ] {
        let (log, mut conn) = SessionLogs::with_index("claude", "s.jsonl");
        rewrite_with_mtime(&log.file, original, t0);
        let rewrite = || rewrite_with_mtime(&log.file, body, mtime);
        in_index_transaction(&mut conn, |ctx| {
            let read = read_log(ctx.existing, ctx.force, &log.file, || {
                if when == BeforeRead {
                    rewrite();
                }
                let parsed = parse_log(&log.file, Source::Claude, None);
                if when == AfterRead {
                    rewrite();
                }
                parsed
            });
            index_log(
                ctx,
                &log.file,
                Source::Claude,
                &mut ReuseStats::default(),
                read,
            )
            .unwrap();
            if when == BeforeCommit {
                rewrite();
            }
        });
        index_chunks(&mut conn).unwrap();
        assert_eq!(fs::metadata(&log.file).unwrap().modified().unwrap(), mtime);
        let first = if when == BeforeRead {
            expected
        } else {
            &["original question"]
        };
        assert_eq!(conn.strings(MESSAGE_TEXT), first);
        let stored: Vec<(Option<f64>, Option<i64>)> =
            read_tuples(&conn, "SELECT mtime,file_size FROM sessions").unwrap();
        let stamp = (when == BeforeCommit)
            .then_some((1_700_000_000.0, i64::try_from(original.len()).unwrap()));
        assert_eq!(stored, [stamp.unzip()], "{when:?}");
        assert_eq!(
            log.opts(false).scan_and_chunk(&mut conn, true).scan.indexed,
            1
        );
        assert_eq!(conn.strings(MESSAGE_TEXT), expected);
        assert_eq!(conn.strings(CHUNK_CONTENT), [expected.join("\n")]);
        assert_eq!(embed_test_chunks(&mut conn), 1);
        conn.seed_session_file("s", "/proj/main.rs");
        let stable = stored_session_rows(&conn, None);
        log.opts(false)
            .assert_scan_counts(&mut conn, true, &[("files_unchanged", 1)]);
        assert_eq!(stored_session_rows(&conn, None), stable);
    }
}

#[test]
fn a_session_without_a_stored_size_preserves_embeddings_and_retries_until_model_returns() {
    let (log, mut conn) = SessionLogs::with_index("claude", "s.jsonl");
    fs::write(&log.file, FRESHNESS_QUESTION).unwrap();
    let mtime = fs::metadata(&log.file).unwrap().modified().unwrap();
    log.opts(false).scan_and_chunk(&mut conn, true);
    assert_eq!(embed_test_chunks(&mut conn), 1);
    conn.seed_session_file("s", "/proj/original.rs");
    conn.batch("UPDATE sessions SET file_size = NULL;");
    let before = stored_session_rows(&conn, None);
    drop(conn);
    rewrite_with_mtime(
        &log.file,
        format!("{FRESHNESS_QUESTION}{FRESHNESS_ANSWER}"),
        mtime,
    );
    let duplicate = log.claude.join("copy/s.jsonl");
    for deferred_files in [1, 1, 2] {
        if deferred_files == 2 {
            fs::create_dir(duplicate.parent().unwrap()).unwrap();
            fs::copy(&log.file, &duplicate).unwrap();
        }
        let mut conn = log.open_index();
        let pass = log.opts(false).scan_and_chunk(&mut conn, false);
        pass.scan.assert_sessions(0, 1, 1);
        assert_eq!(pass.counts["files_deferred"], deferred_files);
        assert_eq!(stored_session_rows(&conn, None), before);
    }
    fs::remove_file(duplicate).unwrap();
    let mut conn = log.open_index();
    assert_eq!(
        log.opts(false).scan_and_chunk(&mut conn, true).scan.indexed,
        1
    );
    conn.assert_strings(MESSAGE_TEXT, &["original question", "appended answer"]);
    drop(conn);

    let mut conn = log.open_index();
    assert_eq!(log.opts(false).scan(&mut conn, true).indexed, 0);
}

fn codex_turn(id: &str, text: &str) -> String {
    let meta = serde_json::json!({"timestamp":"2026-04-27T00:00:00Z","type":"session_meta","payload":{"id":id,"cwd":"/proj"}});
    let turn = serde_json::json!({"timestamp":"2026-04-27T00:00:01Z","type":"response_item","payload":{"role":"user","content":[{"type":"input_text","text":text}]}});
    format!("{meta}\n{turn}")
}

#[test]
fn unreadable_directory_entry_marks_the_root_incompletely_read_and_keeps_the_readable_logs() {
    use std::{io, iter};

    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("real.jsonl");
    fs::write(&path, "{}").unwrap();
    let read_dir =
        |dir: &Path| Ok(iter::once(Err(io::Error::other("injected"))).chain(fs::read_dir(dir)?));
    let mut files = Vec::new();
    assert!(!scan::collect_jsonl_files(
        tmp.path(),
        &mut files,
        Source::Claude,
        0,
        &read_dir
    ));
    assert_eq!(files, [(path.into(), Source::Claude)]);
}

#[test]
fn unreadable_message_text_aborts_chunking_even_under_an_unknown_role() {
    let (_dir, mut conn) = setup_test_db();
    conn.seed_session("s1");
    conn.seed_message("s1", "user", "question");
    conn.batch("INSERT INTO messages(session_id, role, text) VALUES ('s1', 'other', x'ff')");
    let error = index_chunks(&mut conn).unwrap_err();
    assert!(matches!(
        error.downcast_ref(),
        Some(rusqlite::Error::InvalidColumnType(_, name, Type::Blob)) if name == "text"
    ));
    conn.assert_count("qa_chunks", 0);
}

#[track_caller]
fn assert_chunk_pass(
    conn: &mut Connection,
    sessions: usize,
    empty: usize,
    chunks: usize,
) -> chunks::ChunkStats {
    if sessions == 0 {
        conn.batch("CREATE TEMP VIEW messages AS SELECT * FROM unexpected_message_read");
    }
    let (observer, lines) = recording();
    let stats = index_chunks_observed(conn, &observer).unwrap();
    assert_eq!(stats.chunks_created, chunks);
    assert_eq!(
        observer.snapshot()["counts"],
        serde_json::json!({
            "chunks_created_committed": chunks, "sessions_chunk_pending": sessions,
            "sessions_chunk_remaining": 0, "sessions_chunked_committed": sessions,
            "sessions_chunked_empty": empty,
        })
    );
    let mut expected = vec!["index: chunking: started (not yet complete)".to_owned()];
    if sessions == 0 {
        conn.batch("DROP VIEW temp.messages");
        assert_eq!(stats.messages_read, 0);
        expected.push("index: chunking: no pending sessions".to_owned());
    } else {
        expected.push(format!(
            "index: chunking: processed={sessions}/{sessions} unprocessed=0 committed=0"
        ));
        expected.push("index: chunking: committed".to_owned());
    }
    assert_eq!(stable_lines(&lines.borrow()), expected);
    stats
}

fn assert_chunk_rollback(conn: &mut Connection, pending: usize) {
    conn.batch(
        "CREATE TEMP TRIGGER fail_completion BEFORE UPDATE OF chunks_indexed ON sessions
         WHEN NEW.session_id = 's1'
         BEGIN SELECT RAISE(ABORT, 'injected completion failure'); END;",
    );
    let (observer, lines) = recording();

    let error = index_chunks_observed(conn, &observer).unwrap_err();
    assert_eq!(error.to_string(), "injected completion failure");
    assert!(conn.strings(CHUNK_CONTENT).is_empty());
    assert_eq!(
        stable_lines(&lines.borrow()),
        [
            "index: chunking: started (not yet complete)",
            "index: chunking: unfinished; only earlier commit notifications confirm saves"
        ]
    );
    assert_eq!(
        observer.snapshot()["counts"],
        serde_json::json!({
            "chunks_created_committed": 0,
            "sessions_chunk_pending": pending,
            "sessions_chunk_remaining": pending,
            "sessions_chunked_committed": 0,
        })
    );

    conn.batch("DROP TRIGGER fail_completion;");
}

#[test]
fn a_failed_chunk_pass_rolls_back_before_a_retry_reports_the_committed_chunks() {
    let (_dir, mut conn) = setup_test_db();
    assert_chunk_pass(&mut conn, 0, 0, 0);
    conn.seed_session("empty");
    conn.seed_session("empty2");
    conn.seed_session("s1");
    conn.batch("UPDATE sessions SET timestamp = 1234 WHERE session_id = 's1'");
    conn.seed_message("s1", "user", "question");
    conn.seed_message("s1", "unknown-role", "dropped text");
    assert_chunk_rollback(&mut conn, 3);
    conn.assert_count("sessions WHERE chunks_indexed IS NULL", 3);
    assert_chunk_pass(&mut conn, 3, 2, 1);
    conn.assert_strings("SELECT json_array(session_id, content, timestamp, src_rowid_lo, src_rowid_hi) FROM qa_chunks ORDER BY id",
        &[r#"["s1","question",1234,1,1]"#],
    );

    conn.seed_session("later");
    assert_chunk_pass(&mut conn, 1, 1, 0);
}

#[test]
fn chunking_reads_one_session_at_a_time_even_for_large_utf8_messages() {
    let (_dir, mut conn) = setup_test_db();
    let body = "é".repeat(2_097_152);
    for (id, text) in [("a", body.as_str()), ("b", &body), ("c", "x")] {
        conn.seed_session(id);
        conn.seed_message(id, "assistant", text);
    }
    let stats = index_chunks(&mut conn).unwrap();
    assert_eq!(stats.messages_read, 3);
    assert_eq!(stats.peak_session_bytes, body.len());
}

#[test]
fn interleaved_sessions_preserve_message_order_and_search_ranges() {
    let (_dir, mut conn) = setup_test_db();
    conn.batch(
        "WITH RECURSIVE n(i) AS (SELECT 0 UNION ALL SELECT i + 1 FROM n WHERE i < 64)
         INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime)
         SELECT printf('s%03d', i), 'claude', '/f', '/p', 'slug', 0, 0.0 FROM n;
         WITH RECURSIVE n(i) AS (SELECT 0 UNION ALL SELECT i + 1 FROM n WHERE i < 64),
         turns(turn, role) AS
           (VALUES (0, 'user'), (1, 'system'), (2, 'assistant'), (3, 'assistant'))
         INSERT INTO messages (session_id, role, text)
         SELECT printf('s%03d', i), role, printf('session %d turn %d', i, turn)
         FROM turns, n ORDER BY turn, i DESC;",
    );
    let stats = assert_chunk_pass(&mut conn, 65, 0, 65);
    let expected: Vec<_> = (0..65)
        .map(|i| {
            (
                format!("s{i:03}"),
                format!("session {i} turn 0\nsession {i} turn 2\nsession {i} turn 3"),
                65 - i,
                260 - i,
            )
        })
        .collect();
    for sql in [
        "SELECT session_id, content, src_rowid_lo, src_rowid_hi FROM qa_chunks ORDER BY session_id",
        "SELECT session_id, group_concat(text, char(10) ORDER BY rowid)
                FILTER (WHERE role IN ('user','assistant')), min(rowid), max(rowid)
         FROM messages GROUP BY session_id ORDER BY session_id",
    ] {
        let actual: Vec<(String, String, i64, i64)> = read_tuples(&conn, sql).unwrap();
        assert_eq!(actual, expected, "{sql}");
    }
    assert_eq!(stats.messages_read, 260);
    let plan = conn.query_plan(PENDING_ROWS, [1, 260]);
    assert_eq!(
        plan.iter()
            .filter(|step| step.starts_with("SCAN m VIRTUAL TABLE ") && step.contains("><"))
            .count(),
        1,
        "{plan:?}"
    );
    assert!(
        plan.iter().any(|step| step.starts_with("SEARCH s ")
            && step.ends_with("(session_id=?)")
            && !step.contains("AUTOMATIC")),
        "{plan:?}"
    );
    let lookup = conn.query_plan(READ_MESSAGE, [1]);
    assert!(
        lookup
            .iter()
            .any(|step| step.contains("VIRTUAL TABLE") && step.contains('=')),
        "{lookup:?}"
    );
}

#[track_caller]
fn assert_reported_diagnostics(
    unresolved_files: usize,
    conn: &Connection,
    expected: &[FileParseDiagnostics],
) {
    assert_eq!(
        unresolved_files,
        expected.len(),
        "unresolved files in the scan summary"
    );
    assert_eq!(
        load_parse_diagnostics(conn).unwrap(),
        expected,
        "the table read after the chunk pass, which --json and the notes report"
    );
}

#[test]
fn colliding_display_paths_keep_independent_diagnostics_until_each_file_is_resolved() {
    use std::os::unix::ffi::OsStringExt;

    // why-not: no enumeration, because APFS refuses the file names that are not UTF-8 this test needs
    fn index_paths_without_enumeration(conn: &mut Connection, paths: &[PathBuf]) -> usize {
        let scan = ScanCoverage::new(
            paths
                .iter()
                .map(|p| (p.as_path().into(), Source::Claude))
                .collect(),
            [(Source::Claude, scan::RootScan::ReadExcept(Vec::new()))].into(),
        );
        let returned = in_index_transaction(conn, |ctx| {
            index_all(ctx, &scan.inputs, &Observer::default()).unwrap();
            cleanup_parse_diagnostics(ctx.tx, &scan).unwrap()
        });
        index_chunks(conn).unwrap();
        returned
    }

    let (db_dir, mut conn) = setup_test_db();
    let tmp = TempDir::new().unwrap();
    let paths = [
        tmp.path()
            .join(OsString::from_vec(b"bad-\xff.jsonl".to_vec())),
        tmp.path()
            .join(OsString::from_vec(b"bad-\xfe.jsonl".to_vec())),
        tmp.path().join("bad-\u{fffd}.jsonl"),
    ];
    let shown = paths[2].to_str().unwrap();
    fs::write(&paths[2], "invalid JSON\n").unwrap();
    let rows = [
        diagnostic(&paths[2], Source::Claude, [1, 0, 0], false),
        diagnostic(&paths[1], Source::Claude, [0; 3], true),
        diagnostic(&paths[0], Source::Claude, [0; 3], true),
    ];
    let first = index_paths_without_enumeration(&mut conn, &paths);
    assert_reported_diagnostics(first, &conn, &rows);
    assert!(
        load_parse_diagnostics(&conn)
            .unwrap()
            .iter()
            .all(|row| row.file_path.to_string_lossy() == shown)
    );
    drop(conn);
    let mut conn = open_db(&db_dir.path().join("test.db")).unwrap();
    fs::write(
        &paths[2],
        r#"{"type":"user","message":{"content":"readable"}}"#,
    )
    .unwrap();
    for (present, remaining) in [
        (&paths[..], &rows[1..]),
        (&paths[..], &rows[1..]),
        (&paths[1..], &rows[1..2]),
        (&paths[2..], &rows[0..0]),
    ] {
        let unresolved = index_paths_without_enumeration(&mut conn, present);
        assert_reported_diagnostics(unresolved, &conn, remaining);
    }
    conn.assert_strings("SELECT text FROM messages", &["readable"]);
}

#[test]
fn a_failed_automerge_reset_reports_io_failure_after_the_sessions_commit() {
    let (log, mut conn) = SessionLogs::with_index("claude", "saved.jsonl");
    write_conversation(&log.file, &["persisted"]);
    conn.batch(
        "CREATE TRIGGER reject_reset BEFORE INSERT ON messages_config
        WHEN NEW.k = 'automerge' AND NEW.v = 4
        BEGIN SELECT RAISE(ABORT, 'injected reset failure'); END;",
    );
    let error =
        index_from_dirs_observed(&mut conn, &log.opts(false), || false, &Observer::default())
            .err()
            .unwrap();
    assert_eq!(error_envelope(&error).exit_code(), ExitCode::from(74));
    drop(conn);
    let reopened = log.open_index();
    reopened.assert_strings(SESSION_IDS, &["saved"]);
    reopened.assert_strings(MESSAGE_TEXT, &["persisted"]);
    assert_eq!(
        read_scalar::<i64>(
            &reopened,
            "SELECT v FROM messages_config WHERE k='automerge'",
            []
        )
        .unwrap(),
        0
    );
}

#[test]
fn parse_time_counts_only_parsed_logs_and_fts_time_excludes_the_wait_for_them() {
    let (log, mut conn) = SessionLogs::with_index("claude", "a.jsonl");
    write_conversation(&log.file, &["question"]);
    write_conversation(&log.claude.join("b.jsonl"), &["question"]);
    for unchanged in [false, true] {
        let observer = Observer::default();
        index_from_dirs_observed(&mut conn, &log.opts(false), || true, &observer).unwrap();
        let snapshot = observer.snapshot();
        let of = |key: &str| {
            snapshot["seconds"][key]
                .as_f64()
                .unwrap_or_else(|| panic!("{key}: {snapshot}"))
        };
        assert_eq!(of("parse") == 0.0, unchanged, "{snapshot}");
        assert!(of("parse_wait") > 0.0, "{snapshot}");
        assert_eq!(
            of("fts_excluding_parse"),
            of("fts_transaction") - of("parse_wait")
        );
    }
}

#[test]
fn failed_fts_transaction_never_reports_saved_files() {
    for completed in [0, 1] {
        let (log, mut conn) = SessionLogs::with_index("claude", "s.jsonl");
        write_conversation(&log.file, &["question"]);
        if completed == 1 {
            write_conversation(&log.claude.join("other.jsonl"), &["other"]);
        }
        conn.batch(&format!("CREATE TRIGGER fail_session BEFORE INSERT ON sessions WHEN (SELECT count(*) FROM sessions) = {completed} BEGIN SELECT RAISE(ABORT, 'injected FTS failure'); END;"));
        let (observer, lines) = recording();
        let opts = log.opts(false);
        let error = index_from_dirs_observed(&mut conn, &opts, || true, &observer)
            .err()
            .unwrap();
        assert_eq!(
            error.downcast_ref::<rusqlite::Error>().unwrap().to_string(),
            "injected FTS failure"
        );
        let mut expected = serde_json::json!({"files_discovered": completed + 1, "files_remaining": 1, "files_updated_committed": 0});
        if completed > 0 {
            for key in FILE_OUTCOMES {
                expected[key] = usize::from(key == "files_updated").into();
            }
        }
        assert_eq!(observer.snapshot()["counts"], expected);
        assert!(conn.strings(SESSION_IDS).is_empty());
        conn.assert_count("messages", 0);
        assert_eq!(
            stable_lines(&lines.borrow()),
            [
                "index: enumeration: started (not yet complete)",
                "index: enumeration: complete; unavailable roots reported separately",
                "index: fts_transaction: started (not yet complete)",
                "index: index_prepare: started (not yet complete)",
                "index: index_prepare: complete",
                "index: parse_fts: started (not yet complete)",
                "index: parse_fts: unfinished; only earlier commit notifications confirm saves",
                "index: fts_transaction: unfinished; only earlier commit notifications confirm saves"
            ],
            "the FTS transaction is reported unfinished, never committed"
        );
        conn.batch("DROP TRIGGER fail_session;");
        assert_eq!(
            opts.scan_and_chunk(&mut conn, true).scan.indexed,
            completed + 1
        );
    }
}

fn conversation(turns: &[&str]) -> String {
    turns
        .iter()
        .flat_map(|turn| turn.split('\n').enumerate())
        .map(|(i, text)| {
            let role = if i == 0 { "user" } else { "assistant" };
            serde_json::json!({"type": role, "message": {"role": role, "content": text}})
                .to_string()
                + "\n"
        })
        .collect()
}

fn write_conversation(path: &Path, turns: &[&str]) {
    fs::write(path, conversation(turns)).unwrap();
}

#[test]
fn a_session_saved_by_another_writer_after_the_enumeration_keeps_its_rows_and_vectors() {
    use std::rc::Rc;

    for embed_capable in [false, true] {
        let (log, mut conn) = SessionLogs::with_index("claude", "new.jsonl");
        let log = Rc::new(log);
        let opts = log.opts(false);
        let other = Rc::clone(&log);
        let observer = Observer::with_reporter(move |_, line| {
            if line.starts_with("index: enumeration: complete") && !other.file.exists() {
                write_conversation(&other.file, &["new question\nnew answer"]);
                let mut writer = other.open_index();
                let pass = other.opts(false).scan_and_chunk(&mut writer, true);
                pass.scan.assert_sessions(1, 0, 1);
                assert_eq!(embed_test_chunks(&mut writer), 1);
            }
        });
        let scan = index_from_dirs_observed(&mut conn, &opts, || embed_capable, &observer).unwrap();
        scan.assert_sessions(0, 0, 1);
        assert_eq!(observer.snapshot()["counts"]["files_discovered"], 1);
        conn.assert_strings(SESSION_IDS, &["new"]);
        conn.assert_strings(MESSAGE_TEXT, &["new question", "new answer"]);
        conn.assert_strings(EMBEDDED_CONTENTS, &["new question\nnew answer"]);
    }
}

#[test]
fn file_outcome_counts_partition_empty_failed_and_deferred_work() {
    let (log, mut conn) = SessionLogs::with_index("claude", "good.jsonl");
    let opts = log.opts(false);
    opts.assert_scan_counts(&mut conn, true, &[]);

    fs::create_dir(&log.codex).unwrap();
    fs::write(log.codex.join(".jsonl.zst"), "not a zstd stream").unwrap();
    opts.assert_scan_counts(&mut conn, true, &[("files_empty", 1)]);
    assert!(load_parse_diagnostics(&conn).unwrap().is_empty());

    write_conversation(&log.file, &["question"]);
    fs::write(log.claude.join("empty.jsonl"), "\n").unwrap();
    fs::write(log.claude.join("broken.jsonl"), "{broken}\n").unwrap();
    for outcome in ["files_updated", "files_unchanged", "files_deferred"] {
        let model_available = outcome != "files_deferred";
        if !model_available {
            assert_eq!(embed_test_chunks(&mut conn), 1);
            write_conversation(&log.file, &["question", "question"]);
        }
        let mut expected = vec![("files_empty", 2), ("files_failed", 1), (outcome, 1)];
        if outcome == "files_updated" {
            expected.extend([
                ("chunks_created_committed", 1),
                ("sessions_chunk_pending", 1),
            ]);
        }
        opts.assert_scan_counts(&mut conn, model_available, &expected);
    }
}

#[test]
fn a_log_that_was_unreadable_is_read_again_even_though_its_stamp_is_unchanged() {
    let (log, mut conn) = SessionLogs::with_index("claude", "s.jsonl");
    write_conversation(&log.file, &["question"]);
    log.opts(false)
        .scan(&mut conn, true)
        .assert_sessions(1, 0, 1);

    let locked = temporary_mode(&log.file, 0);
    let failed = log.opts(true).scan(&mut conn, true);
    let unreadable = diagnostic(&log.file, Source::Claude, [0; 3], true);
    assert_reported_diagnostics(failed.unresolved_files, &conn, &[unreadable]);
    drop(locked);

    for indexed in [1, 0] {
        let recovered = log.opts(false).scan(&mut conn, true);
        recovered.assert_sessions(indexed, 0, 1);
        assert_reported_diagnostics(recovered.unresolved_files, &conn, &[]);
    }
}

#[test]
fn offline_changes_preserve_the_last_searchable_version_until_reconciliation() {
    use crate::test_support::{claude, files::write};
    for action in ["edit", "move", "duplicate", "remove", "offline"] {
        let (logs, mut conn) = SessionLogs::with_index("claude", "a/item.jsonl");
        let opts = logs.opts(false);
        fs::create_dir(&logs.codex).unwrap();
        write(
            logs.codex.join("rollout-f.jsonl"),
            codex_turn("kept", "unrelated"),
        );
        write(&logs.file, format!("{FRESHNESS_QUESTION}invalid\n"));
        opts.scan_and_chunk(&mut conn, true);
        assert_eq!(embed_test_chunks(&mut conn), 2);
        conn.seed_session_file("item", "/old");
        let before = stored_session_rows(&conn, None);
        let item = stored_session_rows(&conn, Some("item"));
        let kept = stored_session_rows(&conn, Some("kept"));
        let replacement = logs.claude.join("b/item.jsonl");
        let updated = claude::question("replacement question");
        match action {
            "edit" => {
                write(&logs.file, &updated);
            }
            "remove" => fs::remove_file(&logs.file).unwrap(),
            "offline" => fs::rename(&logs.claude, logs.tmp.path().join("away")).unwrap(),
            _ => {
                if action == "move" {
                    fs::remove_file(&logs.file).unwrap();
                }
                write(&replacement, &updated);
            }
        }
        if action != "remove" {
            for _ in 0..2 {
                let stats = opts.scan_and_chunk(&mut conn, false).scan;
                assert_eq!(
                    stats.preserved_embedded,
                    usize::from(action != "offline"),
                    "{action}"
                );
                assert_eq!(stored_session_rows(&conn, None), before, "{action}");
                assert_eq!(load_parse_diagnostics(&conn).unwrap().len(), 1);
            }
        }
        if action == "offline" {
            let hidden = logs.tmp.path().join("codex-away");
            fs::rename(&logs.codex, &hidden).unwrap();
            let rebuild = logs.opts(true);
            rebuild
                .scan_and_chunk(&mut conn, true)
                .scan
                .assert_skipped(&[
                    (Source::Claude, SkippedReason::AllRootsMissing, 1),
                    (Source::Codex, SkippedReason::AllRootsMissing, 1),
                ]);
            assert_eq!(stored_session_rows(&conn, None), before);
            fs::rename(hidden, &logs.codex).unwrap();
            rebuild.scan_and_chunk(&mut conn, true);
            assert_eq!(stored_session_rows(&conn, Some("item")), item);
            continue;
        }
        let removed = action == "remove";
        opts.scan_and_chunk(&mut conn, !removed);
        assert_eq!(stored_session_rows(&conn, Some("kept")), kept);
        conn.assert_count("vec_chunks", 1);
        conn.assert_count("session_files", 0);
        assert_eq!(embed_test_chunks(&mut conn), usize::from(!removed));
        if removed {
            assert!(
                stored_session_rows(&conn, Some("item"))
                    .iter()
                    .all(Vec::is_empty)
            );
        } else {
            conn.assert_strings(
                "SELECT content FROM qa_chunks WHERE session_id='item'",
                &["replacement question"],
            );
        }
    }
}

#[test]
fn pending_sessions_with_gaps_skip_completed_messages_and_keep_empty_sessions() {
    let (_dir, mut db) = setup_test_db();
    for id in ["a", "b", "c", "d", "e", "f"] {
        db.seed_session(id);
    }
    db.seed_message("d", "user", "fourth");
    db.seed_message("b", "user", "second");
    db.seed_message("d", "assistant", "reply");
    db.batch(
        "UPDATE sessions SET chunks_indexed=2 WHERE session_id='c';
              UPDATE sessions SET message_rowid_lo='invalid', message_rowid_hi=2.5 WHERE session_id='d';
              INSERT INTO messages VALUES ('c','user',x'ff'),('unknown','user',x'ff')",
    );
    assert_chunk_pass(&mut db, 5, 3, 2);
    db.assert_strings(
        "SELECT content FROM qa_chunks ORDER BY id",
        &["second", "fourth\nreply"],
    );
    assert_chunk_pass(&mut db, 0, 0, 0);
}

#[test]
fn an_empty_scan_records_zero_parse_and_wait_times() {
    let (log, mut conn) = SessionLogs::with_index("claude", "empty.jsonl");
    let observer = Observer::default();
    index_from_dirs_observed(&mut conn, &log.opts(false), || true, &observer).unwrap();
    let snapshot = observer.snapshot();
    assert_eq!(snapshot["seconds"]["parse"], 0.0);
    assert_eq!(snapshot["seconds"]["parse_wait"], 0.0);
}
