use crate::test_support::TestSql as _;
use crate::test_support::permissions::temporary_mode;
mod archive;
mod chunk_states;
mod refresh;
mod reuse;

use std::ffi::OsString;
use std::io::ErrorKind;
use std::slice;
use std::time::{Duration, SystemTime};

use super::*;
use crate::classify::reclassify_sessions;
use crate::db::{embeddings, open_db, read_tuples, setup_test_db};
use crate::embedder::{MockEmbedder, embed_pending};
use crate::embedding::EMBEDDING_DIMS;
use crate::index_observer::{recording, stable_lines};
use crate::test_support::counts::{FILE_OUTCOMES, completed_counts};
use crate::test_support::{
    LOG_THAT_EDITS_A_FILE, SessionLogs, append_log, rewrite_with_mtime, seed_text_vector,
    stored_session_rows,
};
use crate::test_support::{claude, diagnostic, files};
use rusqlite::types::Type;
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
        index_from_dirs_observed(conn, self, embed_capable, &Observer::default()).unwrap()
    }

    fn scan_and_chunk(&self, conn: &mut Connection, embed_capable: bool) -> IndexedPass {
        let observer = Observer::default();
        let scan = index_from_dirs_observed(conn, self, embed_capable, &observer).unwrap();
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

const VECTOR_CONTENTS: &str = "SELECT json_array(c.content, v.sub_idx, hex(v.embedding)) FROM qa_chunks c JOIN vec_chunks v ON c.id = v.chunk_id ORDER BY c.content, v.sub_idx, hex(v.embedding)";
const VECTOR_IDENTITIES: &str = "SELECT json_array(c.id, c.generation, c.content, v.rowid, hex(v.embedding)) FROM qa_chunks c JOIN vec_chunks v ON c.id = v.chunk_id ORDER BY c.id";
const EMBEDDED_CONTENTS: &str =
    "SELECT c.content FROM qa_chunks c JOIN vec_chunks v ON c.id = v.chunk_id ORDER BY c.id";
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
        protected: None,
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
            index_file_with_parser(
                ctx,
                &log.file,
                &Source::Claude,
                &mut ReuseStats::default(),
                |path, source| {
                    if when == BeforeRead {
                        rewrite();
                    }
                    let parsed = parse_log(path, source, None);
                    if when == AfterRead {
                        rewrite();
                    }
                    parsed
                },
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
    for deferred in [1, 1, 2] {
        if deferred == 2 {
            fs::create_dir(duplicate.parent().unwrap()).unwrap();
            fs::copy(&log.file, &duplicate).unwrap();
        }
        let mut conn = log.open_index();
        let stats = log.opts(false).scan_and_chunk(&mut conn, false).scan;
        stats.assert_sessions(0, deferred, 1);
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

fn claude_and_codex_day() -> (SessionLogs, PathBuf) {
    let log = SessionLogs::new("claude", "c.jsonl");
    let day = log.codex.join("2026/04/27");
    fs::create_dir_all(&day).unwrap();
    (log, day)
}

#[test]
fn a_new_codex_log_is_found_even_when_its_day_directory_mtime_is_unchanged() {
    let (log, day_dir) = claude_and_codex_day();
    let mut conn = log.open_index();
    let day = fs::File::open(&day_dir).unwrap();
    let stamp = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    for (id, text, total) in [
        ("s1", "first codex session", 1),
        ("s2", "second codex session", 2),
    ] {
        fs::write(day_dir.join(format!("{id}.jsonl")), codex_turn(id, text)).unwrap();
        day.set_modified(stamp).unwrap();
        assert_eq!(day.metadata().unwrap().modified().unwrap(), stamp);
        let stats = log.opts(false).scan_and_chunk(&mut conn, true).scan;
        stats.assert_sessions(1, 0, total);
    }
    let mut overlapping = log.opts(false);
    overlapping.codex_archived_dir = Some(day_dir);
    for force in [false, true] {
        overlapping.force = force;
        let pass = overlapping.scan_and_chunk(&mut conn, true);
        assert_eq!(pass.counts["files_discovered"], 4);
        assert_eq!(pass.scan.indexed, if force { 4 } else { 0 });
        assert_eq!(pass.counts["files_unchanged"], if force { 0 } else { 4 });
        conn.assert_count("messages", 2);
    }
    conn.assert_strings(SESSION_IDS, &["s1", "s2"]);
}

fn seed_claude_and_codex() -> (SessionLogs, Connection) {
    let (log, day) = claude_and_codex_day();
    let mut conn = log.open_index();
    fs::write(&log.file, claude::question("claude turn")).unwrap();
    fs::write(day.join("s1.jsonl"), codex_turn("codex-s1", "codex turn")).unwrap();
    assert_eq!(log.opts(false).scan(&mut conn, true).total_sessions, 2);
    (log, conn)
}

#[test]
fn unreadable_codex_subdirectory_keeps_every_session_and_reports_only_unseen_ones_as_preserved() {
    let (log, mut conn) = seed_claude_and_codex();
    fs::write(
        log.codex.join("top.jsonl"),
        codex_turn("codex-top", "codex top turn"),
    )
    .unwrap();
    let opts = log.opts(false);
    opts.scan(&mut conn, true);

    let locked_subdir = log.codex.join("2026");
    let _restore = temporary_mode(&locked_subdir, 0);
    let stats = opts.scan(&mut conn, true);
    let (_empty_db, mut empty) = setup_test_db();
    let no_history = opts.scan(&mut empty, true);
    no_history.assert_skipped(&[(Source::Codex, SkippedReason::IncompleteEnumeration, 0)]);

    assert_eq!(stats.total_sessions, 3, "the unseen s1 session is kept");
    stats.assert_skipped(&[(Source::Codex, SkippedReason::IncompleteEnumeration, 1)]);
}

fn embedded_claude_and_codex_sessions() -> (SessionLogs, Connection) {
    let (log, mut conn) = seed_claude_and_codex();
    index_chunks(&mut conn).unwrap();
    assert_eq!(embed_test_chunks(&mut conn), 2);
    conn.seed_session_file("c", "/proj/c.rs");
    conn.seed_session_file("s1", "/proj/s1.rs");
    (log, conn)
}

#[test]
fn deleting_a_log_clears_its_records_and_preserves_sessions_under_unavailable_roots() {
    use SkippedReason::{AllRootsMissing, IncompleteEnumeration};
    for (force, unavailable, replacement, read_error) in [
        (false, None, None, false),
        (true, None, None, false),
        (false, Some(AllRootsMissing), None, false),
        (true, Some(AllRootsMissing), None, false),
        (false, None, Some(""), false),
        (false, None, Some("invalid JSON\n"), false),
        (false, None, Some(""), true),
        (false, Some(IncompleteEnumeration), Some(""), false),
    ] {
        let (log, mut conn) = embedded_claude_and_codex_sessions();
        let before = stored_session_rows(&conn, Some("s1"));
        conn.assert_strings(SESSION_IDS, &["c", "s1"]);
        fs::remove_file(&log.file).unwrap();
        let fresh = log.claude.join("fresh.jsonl");
        if let Some(body) = replacement {
            fs::write(&fresh, body).unwrap();
        }
        let _restore = read_error.then(|| temporary_mode(&fresh, 0));
        let invalid = replacement.is_some_and(|body| !body.is_empty());
        let diagnostics = (read_error || invalid).then(|| {
            diagnostic(
                &fresh,
                Source::Claude,
                [i64::from(invalid), 0, 0],
                read_error,
            )
        });
        if unavailable == Some(AllRootsMissing) {
            fs::rename(&log.codex, log.tmp.path().join("hidden")).unwrap();
        } else if unavailable == Some(IncompleteEnumeration) {
            let deep = log.codex.join("nested/".repeat(10));
            fs::create_dir_all(&deep).unwrap();
            fs::rename(log.codex.join("2026/04/27/s1.jsonl"), deep.join("s1.jsonl")).unwrap();
            fs::write(log.codex.join("empty.jsonl"), "").unwrap();
        }
        let skipped = unavailable.map(|reason| (Source::Codex, reason, 1));
        let embed_capable = replacement.is_none();
        for _ in 0..2 {
            let stats = log.opts(force).scan(&mut conn, embed_capable);
            assert_eq!(stats.total_sessions, 1);
            conn.assert_strings(SESSION_IDS, &["s1"]);
            conn.assert_strings("SELECT DISTINCT session_id FROM messages", &["s1"]);
            stats.assert_skipped(skipped.as_slice());
            let after = stored_session_rows(&conn, None);
            if force && unavailable.is_none() {
                assert!(after[2..].iter().all(Vec::is_empty));
            } else {
                assert_eq!(after, before);
            }
            if !embed_capable {
                assert_eq!(stats.indexed, 0);
                index_chunks(&mut conn).unwrap();
                assert_eq!(stored_session_rows(&conn, None), before);
            }
            assert_reported_diagnostics(stats.unresolved_files, &conn, diagnostics.as_slice());
        }
    }
}

#[test]
fn complete_scan_preserves_sessions_with_unknown_source() {
    let (_dir, mut conn) = setup_test_db();
    conn.seed_session("unknown");
    conn.batch("UPDATE sessions SET source = 'unknown'");
    let root = TempDir::new().unwrap();
    let stats = IndexOptions::for_roots(root.path(), root.path(), false).scan(&mut conn, true);
    assert_eq!(stats.total_sessions, 1);
    conn.assert_strings("SELECT session_id FROM sessions", &["unknown"]);
}

#[test]
fn rebuild_with_every_root_missing_keeps_all_sessions_and_embeddings() {
    let (mut log, mut conn) = embedded_claude_and_codex_sessions();
    let before = stored_session_rows(&conn, None);
    let codex_before = stored_session_rows(&conn, Some("s1"));
    let live_claude = log.claude;
    log.claude = log.tmp.path().join("missing_claude");
    log.codex = log.tmp.path().join("missing_codex");
    let (_empty_db, mut empty) = setup_test_db();
    log.opts(true).scan(&mut empty, true).assert_skipped(&[]);
    let stats = log.opts(true).scan(&mut conn, true);
    assert_eq!(stats.total_sessions, 2);
    stats.assert_skipped(&[
        (Source::Claude, SkippedReason::AllRootsMissing, 1),
        (Source::Codex, SkippedReason::AllRootsMissing, 1),
    ]);
    assert_eq!(stored_session_rows(&conn, None), before);
    log.claude = live_claude;
    let resumed = log.opts(true).scan(&mut conn, true);
    assert_eq!(resumed.total_sessions, 2);
    resumed.assert_skipped(&[(Source::Codex, SkippedReason::AllRootsMissing, 1)]);
    assert_eq!(stored_session_rows(&conn, Some("s1")), codex_before);
    conn.assert_count("qa_chunks WHERE session_id = 'c'", 0);
}

#[test]
fn only_stored_chunks_protect_their_owner_and_a_null_vector_id_stops_the_scan() {
    let (_dir, conn) = setup_test_db();
    conn.batch("INSERT INTO qa_chunks (id, session_id, content) VALUES (10, 'protected', ''), (20, 'pending', ''), (30, 'partial', '');");
    let vector = vec![1.0; EMBEDDING_DIMS];
    for (id, sub) in [(10, 0), (10, 1), (30, 2), (98, 0), (99, 0)] {
        conn.seed_chunk_vector(id, sub, &vector);
    }
    conn.batch(
        "UPDATE vec_chunks SET chunk_id = CAST(10 AS REAL) WHERE rowid =
             (SELECT rowid FROM vec_chunks WHERE chunk_id = 98);",
    );
    assert_eq!(
        embedded_session_ids(&conn).unwrap(),
        HashSet::from(["protected".into(), "partial".into()])
    );
    conn.batch("UPDATE qa_chunks SET session_id = x'FF' WHERE id = 10");
    conn.run(
        "INSERT INTO vec_chunks (embedding, chunk_id, sub_idx) VALUES (vec_int8(?1), NULL, 0)",
        [vec![0_u8; EMBEDDING_DIMS]],
    );
    assert_eq!(
        embedded_session_ids(&conn).unwrap_err().to_string(),
        "Invalid column type Null at index: 0, name: chunk_id"
    );
}

#[test]
fn taking_over_an_embedded_session_waits_for_the_model_then_replaces_only_its_old_records() {
    for remove_original in [false, true] {
        let (log, mut conn) = SessionLogs::with_index("claude", "a/collision.jsonl");
        let replacement = log.claude.join("b/collision.jsonl");
        let original = claude::user_line("original question", "2026-03-01T00:00:00Z");
        files::write(&log.file, format!("{original}\ninvalid JSON\n"));
        assert_eq!(log.opts(false).scan(&mut conn, true).indexed, 1);
        assert_eq!(index_chunks(&mut conn).unwrap().chunks_created, 1);
        assert_eq!(embed_test_chunks(&mut conn), 1);
        conn.seed_session_file("collision", "/proj/original.rs");
        files::write(
            &replacement,
            r#"{"type":"user","message":{"role":"user","content":"replacement question"},"timestamp":"2026-03-02T00:00:00Z"}"#,
        );
        let before = stored_session_rows(&conn, None);
        let diagnostic = diagnostic(&log.file, Source::Claude, [1, 0, 0], false);
        if remove_original {
            fs::remove_file(&log.file).unwrap();
        }

        for _ in 0..2 {
            let stats = log.opts(false).scan(&mut conn, false);
            stats.assert_sessions(0, 1, 1);
            index_chunks(&mut conn).unwrap();
            assert_reported_diagnostics(
                stats.unresolved_files,
                &conn,
                slice::from_ref(&diagnostic),
            );
            assert_eq!(stored_session_rows(&conn, None), before);
        }
        let resumed = log.opts(false).scan(&mut conn, true);
        resumed.assert_sessions(1, 0, 1);
        assert_eq!(
            conn.strings(
                "SELECT json_array(session_id, file_path, timestamp, project) FROM sessions"
            ),
            [
                serde_json::json!(["collision", replacement, 1_772_409_600_000_i64, ""])
                    .to_string()
            ]
        );
        conn.assert_strings(MESSAGE_TEXT, &["replacement question"]);
        assert_eq!(index_chunks(&mut conn).unwrap().chunks_created, 0);
        conn.assert_strings(CHUNK_CONTENT, &["replacement question"]);
        let [session_rows, _, _, embeddings, touched_files] = stored_session_rows(&conn, None);
        assert!(embeddings.is_empty() && touched_files.is_empty());
        let (_fresh_dir, mut fresh) = setup_test_db();
        let replacement_only =
            IndexOptions::for_roots(replacement.parent().unwrap(), &log.codex, false);
        replacement_only.scan_and_chunk(&mut fresh, true);
        assert_eq!(
            session_rows,
            stored_session_rows(&fresh, None)[0],
            "the new owner's entire session row matches a fresh index of the same file"
        );
        let expected = (!remove_original).then_some(diagnostic);
        assert_reported_diagnostics(resumed.unresolved_files, &conn, expected.as_slice());

        if !remove_original {
            fs::remove_file(&log.file).unwrap();
        }
        fs::remove_file(&replacement).unwrap();
        let removed = log.opts(false).scan(&mut conn, false);
        assert_eq!(removed.total_sessions, 0);
        index_chunks(&mut conn).unwrap();
        assert_reported_diagnostics(removed.unresolved_files, &conn, &[]);
        assert!(stored_session_rows(&conn, None).iter().all(Vec::is_empty));
    }
}

#[test]
fn scanning_skips_symlinks_indexes_depth_nine_and_reports_depth_ten() {
    use std::os::unix::fs::symlink;

    let (log, mut conn) = SessionLogs::with_index("claude", "real.jsonl");
    fs::write(&log.file, FRESHNESS_QUESTION).unwrap();
    symlink(&log.file, log.claude.join("link.jsonl")).unwrap();
    let opts = log.opts(false);
    let first = opts.scan(&mut conn, true);
    first.assert_sessions(1, 0, 1);
    conn.assert_strings(SESSION_IDS, &["real"]);
    first.assert_skipped(&[]);

    let edge = log.claude.join("d0/d1/d2/d3/d4/d5/d6/d7/d8");
    let deep = edge.join("d9");
    fs::create_dir_all(&deep).unwrap();
    for path in [edge.join("edge.jsonl"), deep.join("deep.jsonl")] {
        fs::write(path, FRESHNESS_QUESTION).unwrap();
    }
    let next = opts.scan(&mut conn, true);
    conn.assert_strings(SESSION_IDS, &["edge", "real"]);
    next.assert_skipped(&[(Source::Claude, SkippedReason::IncompleteEnumeration, 0)]);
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
fn session_root_overrides_preserve_empty_values_and_independent_defaults() {
    for (claude, config, expected) in [
        (None, None, "/home/.claude/projects"),
        (None, Some("/config"), "/config/projects"),
        (None, Some(""), "projects"),
        (Some("/custom"), Some("/config"), "/custom"),
        (Some(""), Some("/config"), ""),
    ] {
        for live in [None, Some(""), Some("/live")] {
            for archive in [None, Some(""), Some("/archive")] {
                let roots = IndexOptions::resolve(Path::new("/home"), false, |key| {
                    match key {
                        "RECALL_CLAUDE_DIR" => claude,
                        "CLAUDE_CONFIG_DIR" => config,
                        "RECALL_CODEX_DIR" => live,
                        "RECALL_CODEX_ARCHIVED_DIR" => archive,
                        _ => None,
                    }
                    .map(OsString::from)
                });
                let expected_archive = match (live, archive) {
                    (None, None) => Some("/home/.codex/archived_sessions"),
                    (_, Some("/archive")) => Some("/archive"),
                    _ => None,
                };
                assert_eq!(roots.claude_dir, Path::new(expected));
                assert_eq!(
                    roots.codex_dir,
                    Path::new(live.unwrap_or("/home/.codex/sessions"))
                );
                assert_eq!(
                    roots.codex_archived_dir.as_deref(),
                    expected_archive.map(Path::new),
                    "live={live:?}, archive={archive:?}"
                );
            }
        }
    }
}

#[test]
fn relative_and_empty_roots_preserve_their_stored_sessions() {
    let (log, mut conn) = seed_claude_and_codex();
    for root in [Path::new("src"), Path::new("")] {
        let opts = IndexOptions::for_roots(root, &log.codex, false);
        let stats = opts.scan(&mut conn, true);
        stats.assert_skipped(&[(Source::Claude, SkippedReason::IncompleteEnumeration, 1)]);
        conn.assert_strings(
            "SELECT source FROM sessions ORDER BY source",
            &["claude", "codex"],
        );
    }
}

fn seed_legacy_chunk(conn: &Connection, id: i64, content: &str) {
    conn.seed_chunk(id, content);
    seed_text_vector(conn, id, content);
}

#[test]
fn legacy_ranges_are_backfilled_only_when_every_stored_chunk_matches_in_order() {
    let long = "界".repeat(3_000);
    for (first, stored, matches) in [
        ("first", vec!["first", "q\na\nb"], true),
        (&long, vec![long.as_str()], true),
        (&long, vec![long.as_str(), "q\na\nb"], true),
        ("first", vec!["first"], false),
        ("first", vec!["first", "q\na\nb", "extra"], false),
        ("first", vec!["first", "q\na"], false),
        ("first", vec!["q\na\nb", "first"], false),
    ] {
        let (_dir, mut conn) = setup_test_db();
        conn.seed_session("s1");
        conn.run(
            "INSERT INTO messages(rowid, session_id, role, text) VALUES
            (10, 's1', 'user', ?1), (20, 's1', 'system', 'unrecognized role'),
            (30, 's1', 'user', 'q'), (40, 's1', 'assistant', 'a'),
            (45, 'other', 'user', 'interleaved'), (50, 's1', 'assistant', 'b')",
            [first],
        );
        if matches && stored.len() == 1 {
            conn.batch("DELETE FROM messages WHERE rowid <> 10");
        }
        for (id, content) in (1..).zip(&stored) {
            seed_legacy_chunk(&conn, id, content);
        }
        let vectors = conn.strings(VECTOR_IDENTITIES);
        let count = backfill_rowid_ranges(&mut conn).unwrap();
        assert_eq!(count, usize::from(matches), "{stored:?}");
        let ranges = conn
            .strings("SELECT json_array(src_rowid_lo, src_rowid_hi) FROM qa_chunks ORDER BY id");
        let expected = if matches {
            ["[10,10]", "[30,50]"][..stored.len()].to_vec()
        } else {
            vec!["[null,null]"; stored.len()]
        };
        assert_eq!(ranges, expected, "{stored:?}");
        assert_eq!(conn.strings(VECTOR_IDENTITIES), vectors);
    }
}

#[test]
fn invalid_legacy_columns_abort_without_marking_sessions_or_backfilling_ranges() {
    for (column, corrupt) in [
        (
            "text",
            "INSERT INTO messages(session_id, role, text) VALUES ('s1', 'other', x'ff')",
        ),
        ("timestamp", "UPDATE sessions SET timestamp = x'ff'"),
        ("content", "UPDATE qa_chunks SET content = x'ff'"),
        (
            "content",
            "INSERT INTO sessions(session_id, source, file_path) VALUES ('s2', 'claude', '/second');
             INSERT INTO messages(session_id, role, text) VALUES ('s2', 'user', 'next'), ('s2', 'user', 'expected');
             INSERT INTO qa_chunks(session_id, content) VALUES ('s2', 'next'), ('s2', 'wrong'), ('s2', x'ff');
             CREATE TRIGGER early_update BEFORE UPDATE OF src_rowid_lo ON qa_chunks WHEN OLD.session_id='s2'
             BEGIN SELECT RAISE(ABORT, 'updated before decoding every stored chunk'); END;",
        ),
        (
            "content",
            "UPDATE qa_chunks SET content=x'ff';
             INSERT INTO messages(session_id,role,text) VALUES ('s1','user','another question');
             INSERT INTO qa_chunks(session_id,content) VALUES ('s1', CAST(x'ff' AS TEXT));",
        ),
        ("file_path", "UPDATE sessions SET file_path = x'ff'"),
    ] {
        let (_dir, mut conn) = setup_test_db();
        conn.seed_session("s1");
        conn.seed_message("s1", "user", "question");
        let rejected = |error: Option<anyhow::Error>| {
            matches!(
                error.as_ref().and_then(anyhow::Error::downcast_ref),
                Some(rusqlite::Error::InvalidColumnType(_, name, Type::Blob)) if name == column
            )
        };
        if column == "text" {
            conn.batch(corrupt);
            assert!(
                rejected(index_chunks(&mut conn).err()),
                "unknown role with unreadable text"
            );
            conn.assert_count("qa_chunks", 0);
        }
        seed_legacy_chunk(&conn, 1, "question");
        if column != "text" {
            conn.batch(corrupt);
        }
        let result = if column == "file_path" {
            backfill_session_files(&mut conn, |_| panic!("invalid row reached input lookup"), |_, _| {
                panic!("invalid pending row was visited")
            })
        } else {
            backfill_rowid_ranges(&mut conn)
        };
        assert!(rejected(result.err()), "{column}");
        conn.assert_count("qa_chunks WHERE src_rowid_lo IS NOT NULL OR src_rowid_hi IS NOT NULL", 0);
        conn.assert_count("sessions WHERE files_scanned IS NOT NULL", 0);
    }
}

#[test]
fn indexing_keeps_valid_edit_and_write_paths_separate_from_message_and_chunk_text() {
    let (log, mut conn) = SessionLogs::with_index("claude", "edit_session.jsonl");
    let mut blocks = vec![serde_json::json!({"type":"text", "text":"doing the edits"})];
    for (name, path) in [
        ("Edit", "/proj/alpha.rs"),
        ("Write", "/proj/beta.rs"),
        ("Edit", "/proj/bad\nname.rs"),
        ("Write", &"a".repeat(100_000)),
        ("Edit", ""),
    ] {
        let input = if name == "Edit" {
            serde_json::json!({"file_path":path,"old_string":"before","new_string":"after"})
        } else {
            serde_json::json!({"file_path":path,"content":"written text"})
        };
        let id = format!("tool-{}", blocks.len());
        blocks.push(serde_json::json!({"type":"tool_use","id":id,"name":name,"input":input}));
    }
    let user = r#"{"type":"user","message":{"role":"user","content":"please edit"}}"#;
    let reply =
        serde_json::json!({"type":"assistant","message":{"role":"assistant","content":blocks}});
    fs::write(&log.file, format!("{user}\n{reply}\n")).unwrap();
    log.opts(false).scan_and_chunk(&mut conn, true);
    conn.assert_strings(
        "SELECT session_id || ' ' || path FROM session_files ORDER BY path",
        &["edit_session /proj/alpha.rs", "edit_session /proj/beta.rs"],
    );
    conn.assert_strings(MESSAGE_TEXT, &["please edit", "doing the edits"]);
    conn.assert_strings(CHUNK_CONTENT, &["please edit\ndoing the edits"]);
}

#[test]
fn legacy_file_backfill_retries_only_unseen_or_unreadable_known_sources() {
    let (_db, mut conn) = setup_test_db();
    let tmp = TempDir::new().unwrap();
    let path = |name: &str| tmp.path().join(name);
    let rows = [
        ("unseen", "claude", "unseen.jsonl"),
        ("unreadable", "claude", "unreadable.jsonl"),
        ("unknown", "other", "unknown.jsonl"),
        ("empty", "claude", "empty.jsonl"),
        ("nameless", "codex", ".jsonl.zst"),
    ];
    for (id, source, name) in rows {
        conn.run(
            "INSERT INTO sessions (session_id, source, file_path) VALUES (?1, ?2, ?3)",
            rusqlite::params![id, source, path(name).to_str().unwrap()],
        );
    }
    fs::write(path("unseen.jsonl"), LOG_THAT_EDITS_A_FILE).unwrap();
    fs::write(path("empty.jsonl"), "").unwrap();
    fs::write(path(".jsonl.zst"), LOG_THAT_EDITS_A_FILE).unwrap();
    let mut inputs = HashSet::from([
        path("unreadable.jsonl"),
        path("empty.jsonl"),
        path(".jsonl.zst"),
    ]);
    let pending = "SELECT session_id FROM sessions WHERE files_scanned IS NULL ORDER BY session_id";
    let files = "SELECT session_id || ' ' || path FROM session_files ORDER BY session_id";
    let run = |conn: &mut Connection, inputs: &HashSet<PathBuf>, pending| {
        let mut visited = 0;
        let is_input = |path: &Path| {
            assert_ne!(pending, 0, "completed sessions need no input lookup");
            inputs.contains(path)
        };
        let marked = backfill_session_files(conn, is_input, |done, total| {
            assert_eq!((done, total), (visited, pending));
            visited += 1;
        })
        .unwrap();
        assert_eq!(visited, pending);
        marked
    };
    assert_eq!(run(&mut conn, &inputs, 5), 3);
    assert_eq!(conn.strings(pending), ["unreadable", "unseen"]);
    assert!(conn.strings(files).is_empty());
    assert_eq!(
        load_parse_diagnostics(&conn).unwrap(),
        [diagnostic(
            path("unreadable.jsonl"),
            Source::Claude,
            [0; 3],
            true
        )]
    );

    for (_, _, name) in rows {
        fs::write(path(name), LOG_THAT_EDITS_A_FILE).unwrap();
        inputs.insert(path(name));
    }
    for expected_marked in [2, 0] {
        assert_eq!(run(&mut conn, &inputs, expected_marked), expected_marked);
        assert!(conn.strings(pending).is_empty());
        assert!(load_parse_diagnostics(&conn).unwrap().is_empty());
        assert_eq!(
            conn.strings(files),
            ["unreadable /proj/edited.rs", "unseen /proj/edited.rs"]
        );
    }
}

#[test]
fn settling_uses_the_scanned_paths_and_reads_the_current_database_and_files() {
    let (log, mut conn) = SessionLogs::with_index("claude", "legacy.jsonl");
    fs::write(&log.file, LOG_THAT_EDITS_A_FILE).unwrap();
    let locked = log.claude.join("locked.jsonl");
    fs::copy(&log.file, &locked).unwrap();
    let stats = log.opts(false).scan(&mut conn, true);
    let moved = log.claude.join("late.jsonl");
    fs::rename(&log.file, &moved).unwrap();
    let _restore = temporary_mode(&locked, 0);
    let writer = log.open_index();
    writer.batch("UPDATE sessions SET files_scanned = NULL; DELETE FROM session_files;");
    writer.run(
        "INSERT INTO sessions (session_id, source, file_path) VALUES ('late', 'claude', ?1)",
        [moved.to_str().unwrap()],
    );

    let (_, diagnostics) = settle(&mut conn, stats.seen_paths, &Observer::default()).unwrap();
    assert_eq!(
        diagnostics,
        [&log.file, &locked].map(|p| diagnostic(p, Source::Claude, [0; 3], true))
    );
    assert_eq!(
        writer.strings(
            "SELECT session_id FROM sessions WHERE files_scanned IS NULL ORDER BY session_id"
        ),
        ["late", "legacy", "locked"]
    );
    writer.assert_count("session_files", 0);
}

impl chunks::ChunkStats {
    #[track_caller]
    fn assert_reads(&self, scans: usize, batches: usize, messages: usize) {
        assert_eq!(self.message_scans(), scans);
        assert_eq!(self.message_batches, batches);
        assert_eq!(self.messages_read, messages);
    }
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
        stats.assert_reads(0, 0, 0);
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
fn chunk_batches_count_utf8_source_bytes() {
    let (_dir, mut conn) = setup_test_db();
    let body = "é".repeat(2_097_152);
    for (id, text) in [("a", body.as_str()), ("b", &body), ("c", "x")] {
        conn.seed_session(id);
        conn.seed_message(id, "system", text);
    }
    assert_eq!(index_chunks(&mut conn).unwrap().message_batches, 2);
}

#[test]
fn chunk_batches_of_65_interleaved_sessions_preserve_order_and_search_ranges() {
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
    stats.assert_reads(1, 2, 260);
    // why-not: whole plan rows, because index names and the FTS5 index string change with the SQLite version and schema
    conn.batch(CREATE_CHUNK_MESSAGE_ROWS);
    let plan = |sql: &str, params: &[&str]| -> [String; 2] {
        conn.query_plan(sql, rusqlite::params_from_iter(params))
            .try_into()
            .expect("expected exactly two plan rows")
    };
    let [outer, inner] = plan(STAGE_CHUNK_MESSAGES, &[]);
    assert!(outer.starts_with("SCAN m VIRTUAL TABLE "), "{outer}");
    assert!(
        inner.starts_with("SEARCH s ")
            && inner.ends_with("(session_id=?)")
            && !inner.contains("AUTOMATIC"),
        "{inner}"
    );
    let [outer, inner] = plan(READ_CHUNK_BATCH, &["s000", "s064"]);
    assert!(outer.starts_with("SEARCH r USING PRIMARY KEY "), "{outer}");
    assert!(
        inner.starts_with("SCAN m VIRTUAL TABLE ") && inner.contains('='),
        "{inner}"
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
fn stored_parse_diagnostics_follow_the_file_through_read_failures_root_outages_and_repairs() {
    let (log, mut conn) = SessionLogs::with_index("claude", "partial.jsonl");
    let valid = b"{\"type\":\"user\",\"message\":{\"content\":\"retained question\"}}\n";
    fs::write(
        &log.file,
        [
            valid.as_slice(),
            b"broken\nbad\n\xff\n\xfe\n\xf5\n{\"message\":",
        ]
        .concat(),
    )
    .unwrap();
    let lines = [2, 3, 1];
    let partial = [diagnostic(&log.file, Source::Claude, lines, false)];
    let scan = |conn: &mut Connection, model, expected: &[FileParseDiagnostics]| {
        let stats = log.opts(false).scan_and_chunk(conn, model).scan;
        assert_reported_diagnostics(stats.unresolved_files, conn, expected);
        stats
    };
    assert_eq!(scan(&mut conn, true, &partial).indexed, 1);
    assert_eq!(embed_test_chunks(&mut conn), 1);
    let saved = stored_session_rows(&conn, None);
    drop(conn);
    let mut conn = log.open_index();
    assert_eq!(scan(&mut conn, true, &partial).indexed, 0);
    assert_eq!(stored_session_rows(&conn, None), saved);

    let original = fs::metadata(&log.file).unwrap();
    let restore = temporary_mode(&log.file, 0);
    let error = fs::File::open(&log.file).expect_err("fixture must deny reads");
    assert_eq!(error.kind(), ErrorKind::PermissionDenied);
    let attempt = log.opts(true).scan(&mut conn, true);
    drop(restore);
    index_chunks(&mut conn).unwrap();
    attempt.assert_sessions(0, 0, 1);
    assert_reported_diagnostics(
        attempt.unresolved_files,
        &conn,
        &[diagnostic(&log.file, Source::Claude, lines, true)],
    );
    assert_eq!(stored_session_rows(&conn, None), saved);
    assert_eq!(
        fs::metadata(&log.file).unwrap().modified().unwrap(),
        original.modified().unwrap()
    );
    assert_eq!(scan(&mut conn, true, &partial).indexed, 1);

    fs::write(&log.file, valid).unwrap();
    let before_preservation = stored_session_rows(&conn, None);
    assert_eq!(scan(&mut conn, false, &partial).preserved_embedded, 1);
    assert_eq!(stored_session_rows(&conn, None), before_preservation);
    let hidden = log.tmp.path().join("hidden");
    fs::rename(&log.claude, &hidden).unwrap();
    scan(&mut conn, true, &partial).assert_skipped(&[(
        Source::Claude,
        SkippedReason::AllRootsMissing,
        1,
    )]);
    fs::rename(hidden, &log.claude).unwrap();
    assert_eq!(scan(&mut conn, true, &[]).indexed, 1);
    conn.assert_strings("SELECT text FROM messages", &["retained question"]);

    let tail = log.claude.join("tail.jsonl");
    fs::write(
        &tail,
        "{\"type\":\"user\",\"message\":{\"content\":\"completed by append",
    )
    .unwrap();
    let unresolved = [diagnostic(&tail, Source::Claude, [0, 0, 1], false)];
    assert_eq!(scan(&mut conn, true, &unresolved).total_sessions, 1);
    append_log(&tail, "\"}}\n");
    assert_eq!(scan(&mut conn, true, &[]).total_sessions, 2);
    conn.assert_strings(MESSAGE_TEXT, &["retained question", "completed by append"]);
    fs::remove_file(tail).unwrap();
    let empty = log.claude.join("no-messages.jsonl");
    fs::write(&empty, "invalid\n").unwrap();
    let without_session = [diagnostic(&empty, Source::Claude, [1, 0, 0], false)];
    assert_eq!(scan(&mut conn, true, &without_session).total_sessions, 1);
    fs::remove_file(empty).unwrap();
    scan(&mut conn, true, &[]);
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
        let error = index_from_dirs_observed(&mut conn, &opts, true, &observer)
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
                "index: fts_transaction: started (not yet complete)",
                "index: enumeration: started (not yet complete)",
                "index: enumeration: complete; unavailable roots reported separately",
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
fn a_model_absent_run_reconciles_an_unembedded_log_that_grew_and_defers_the_embedded_one() {
    let (log, mut conn) = SessionLogs::with_index("claude", "embedded.jsonl");
    let opts = log.opts(false);
    write_conversation(&log.file, &["embedded question"]);
    opts.scan_and_chunk(&mut conn, true);
    embed_test_chunks(&mut conn);
    let embedded = conn.strings(VECTOR_IDENTITIES);
    write_conversation(&log.file, &["embedded question", "embedded follow-up"]);
    let unembedded = log.claude.join("unembedded.jsonl");
    write_conversation(&unembedded, &["pending question"]);
    opts.scan_and_chunk(&mut conn, false);
    assert_eq!(
        conn.strings(CHUNK_RANGES),
        [
            r#"["embedded question",1,1]"#,
            r#"["pending question",2,2]"#
        ]
    );
    let pending_chunk_identity =
        "SELECT json_array(id, generation) FROM qa_chunks WHERE content = 'pending question'";
    let identity_before = conn.strings(pending_chunk_identity);
    conn.batch(
        "UPDATE qa_chunks SET vec_rowid_lo = (SELECT min(rowid) FROM vec_chunks),
                              vec_rowid_hi = (SELECT max(rowid) FROM vec_chunks)
         WHERE content = 'pending question';",
    );

    write_conversation(&unembedded, &["pending question", "appended question"]);
    opts.assert_scan_counts(
        &mut conn,
        false,
        &[
            ("files_updated", 1),
            ("files_deferred", 1),
            ("chunks_matched_committed", 1),
            ("chunks_reconciled_created_committed", 1),
        ],
    );
    assert_eq!(
        conn.strings(pending_chunk_identity),
        identity_before,
        "the matched chunk keeps its id and generation"
    );
    assert_eq!(
        conn.strings(CHUNK_RANGES),
        [
            r#"["embedded question",1,1]"#,
            r#"["pending question",2,2]"#,
            r#"["appended question",3,3]"#,
        ]
    );
    conn.assert_strings(
        "SELECT text FROM messages WHERE session_id = 'unembedded' ORDER BY rowid",
        &["pending question", "appended question"],
    );
    assert_eq!(
        conn.strings(VECTOR_IDENTITIES),
        embedded,
        "the deferred session keeps its chunk and vector rows"
    );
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
fn a_later_index_writer_keeps_its_session_and_vectors_when_an_earlier_scan_finishes() {
    use rusqlite::{Error as SqliteError, ErrorCode};
    use std::{cell::RefCell, rc::Rc};

    for embed_capable in [false, true] {
        let (log, mut conn) = SessionLogs::with_index("claude", "new.jsonl");
        let writer = log.open_index();
        writer.busy_timeout(Duration::ZERO).unwrap();
        let later = Rc::new(RefCell::new(writer));
        let writer = Rc::clone(&later);
        let opts = log.opts(false);
        let path = log.file.clone();
        let observer = Observer::with_reporter(move |_, line| {
            if line.starts_with("index: enumeration: complete") {
                assert!(!path.exists(), "enumeration must finish once");
                write_conversation(&path, &["new question\nnew answer"]);
                let error = index_from_dirs_observed(
                    &mut writer.borrow_mut(),
                    &opts,
                    true,
                    &Observer::default(),
                )
                .err()
                .expect("enumeration holds the immediate write transaction");
                assert_eq!(
                    error
                        .downcast_ref::<SqliteError>()
                        .and_then(SqliteError::sqlite_error_code),
                    Some(ErrorCode::DatabaseBusy),
                    "{error:#}"
                );
            }
        });
        let opts = log.opts(false);
        index_from_dirs_observed(&mut conn, &opts, embed_capable, &observer).unwrap();
        assert!(conn.strings(SESSION_IDS).is_empty());
        let mut later = later.borrow_mut();
        assert_eq!(opts.scan_and_chunk(&mut later, true).scan.indexed, 1);
        assert_eq!(embed_test_chunks(&mut later), 1);
        conn.assert_strings(SESSION_IDS, &["new"]);
        conn.assert_strings(MESSAGE_TEXT, &["new question", "new answer"]);
        conn.assert_strings(EMBEDDED_CONTENTS, &["new question\nnew answer"]);
        assert_eq!(
            conn.strings(VECTOR_CONTENTS),
            later.strings(VECTOR_CONTENTS)
        );
    }
}

#[test]
fn removing_or_replacing_a_log_deletes_only_vectors_in_its_own_recorded_range() {
    for (replace_log, foreign_range) in [(false, false), (false, true), (true, false), (true, true)]
    {
        let (log, mut conn) = SessionLogs::with_index("claude", "a.jsonl");
        write_conversation(&log.file, &["a question\na answer"]);
        write_conversation(
            &log.claude.join("b.jsonl"),
            &["b question\nb answer", "b follow-up\nb second answer"],
        );
        assert_eq!(log.opts(false).scan(&mut conn, true).indexed, 2);
        index_chunks(&mut conn).unwrap();
        assert_eq!(
            embed_pending(&mut conn, &MockEmbedder::with_vectors_per_text(2))
                .unwrap()
                .embedded,
            3
        );
        let a = conn.scalar::<i64>("SELECT id FROM qa_chunks WHERE session_id = 'a'", []);
        let other_ranges = "SELECT json_array(id,vec_rowid_lo,vec_rowid_hi) FROM qa_chunks WHERE session_id='b' ORDER BY id";
        let ranges = conn.strings(other_ranges);
        let mut survivors = embeddings(&conn);
        assert_eq!(survivors.len(), 6);
        assert_eq!(survivors.iter().filter(|row| row.1 == a).count(), 2);
        conn.assert_count(
            "vec_chunks v JOIN qa_chunks c ON c.id=v.chunk_id WHERE c.session_id='b'",
            4,
        );
        if !foreign_range {
            survivors.retain(|(_, owner, _, _)| *owner != a);
        }
        if foreign_range {
            conn.batch(
                "UPDATE qa_chunks SET (vec_rowid_lo, vec_rowid_hi) =
             (SELECT min(vec_rowid_lo), max(vec_rowid_hi) FROM qa_chunks WHERE session_id = 'b')
             WHERE session_id = 'a'",
            );
        }
        if replace_log {
            write_conversation(&log.file, &["replacement"]);
        } else {
            fs::remove_file(&log.file).unwrap();
        }
        let counts = log.opts(false).scan_and_chunk(&mut conn, true).counts;
        assert_eq!(counts["chunks_removed_committed"], usize::from(replace_log));
        let remaining = conn.strings("SELECT content FROM qa_chunks WHERE session_id = 'a'");
        assert_eq!(
            remaining,
            if replace_log {
                &["replacement"][..]
            } else {
                &[]
            }
        );
        assert_eq!(conn.strings(other_ranges), ranges);
        assert_eq!(embeddings(&conn), survivors);
    }
}
