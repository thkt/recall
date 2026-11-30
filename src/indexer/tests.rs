mod refresh;
mod reuse;

use std::ffi::OsString;
use std::slice;
use std::time::{Duration, SystemTime};

use super::*;
use crate::classify::reclassify_sessions;
use crate::db::{
    collect_strings, open_db, seed_chunk_vector, seed_session, seed_session_file, setup_test_db,
};
use crate::embedder::{EmbedOptions, MockEmbedder, embed_pending, embed_pending_observed};
use crate::index_observer::{recording, stable_lines};
use crate::parser::LineDiagnostics;
use crate::test_support::counts::scan_counts;
use tempfile::TempDir;

impl<'a> IndexOptions<'a> {
    pub(crate) fn incremental(claude_dir: &'a Path, codex_dir: &'a Path) -> Self {
        Self {
            force: false,
            claude_dir,
            codex_dir,
            codex_archived_dir: None,
        }
    }
}

pub(crate) fn index_from_dirs(
    conn: &mut Connection,
    opts: &IndexOptions,
    embed_capable: bool,
) -> Result<IndexStats> {
    index_from_dirs_observed(conn, opts, embed_capable, &Observer::default())
}

#[test]
fn reindexing_unchanged_logs_indexes_nothing_and_leaves_stored_rows_unchanged() {
    let (_dir, mut conn) = setup_test_db();
    let log = OneLog::new("claude", "s.jsonl");
    fs::write(
            &log.file,
            concat!(
                r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"steady question"},"timestamp":"2026-03-01T00:00:00Z"}"#,
                "\n",
                r#"{"type":"assistant","cwd":"/proj","message":{"role":"assistant","content":"steady answer"},"timestamp":"2026-03-01T00:00:01Z"}"#,
            ),
        )
        .unwrap();
    let opts = log.opts();

    scan_and_chunk(&mut conn, &opts, true);
    let before = stored_session_rows(&conn);

    let stats = scan_and_chunk(&mut conn, &opts, true);

    assert_eq!(stats.indexed, 0, "an unchanged tree re-parses nothing");
    assert_eq!(
        stored_session_rows(&conn),
        before,
        "re-index of an unchanged tree must not grow or rewrite the DB"
    );
}

#[test]
fn a_log_that_grew_since_the_last_run_is_parsed_again_into_the_same_session() {
    let (_dir, mut conn) = setup_test_db();
    let log = OneLog::new("claude", "s.jsonl");
    fs::write(
            &log.file,
            concat!(
                r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"first question"},"timestamp":"2026-03-01T00:00:00Z"}"#,
                "\n",
            ),
        )
        .unwrap();
    let opts = log.opts();
    index_from_dirs(&mut conn, &opts, true).unwrap();

    let mut all = fs::read_to_string(&log.file).unwrap();
    all.push_str(
            r#"{"type":"assistant","cwd":"/proj","message":{"role":"assistant","content":"appended answer"},"timestamp":"2026-03-01T00:00:01Z"}"#,
        );
    rewrite_with_mtime(&log.file, &all, SystemTime::now() + Duration::from_secs(10));

    let stats = index_from_dirs(&mut conn, &opts, true).unwrap();

    assert_eq!(stats.indexed, 1, "the appended file must be re-parsed");
    let sessions = query_i64(&conn, "SELECT COUNT(*) FROM sessions");
    assert_eq!(
        sessions, 1,
        "re-index upserts the session, not duplicates it"
    );
    let appended = query_i64(
        &conn,
        "SELECT COUNT(*) FROM messages WHERE messages MATCH 'appended answer'",
    );
    assert_eq!(appended, 1, "the appended message must be searchable");
    let original = query_i64(
        &conn,
        "SELECT COUNT(*) FROM messages WHERE messages MATCH 'first question'",
    );
    assert_eq!(
        original, 1,
        "re-parsing the appended file must keep the original message searchable"
    );
}

const FRESHNESS_QUESTION: &str = concat!(
    r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"original question"}}"#,
    "\n",
);
const FRESHNESS_ANSWER: &str = concat!(
    r#"{"type":"assistant","message":{"role":"assistant","content":"appended answer"}}"#,
    "\n",
);

fn rewrite_with_mtime(path: &Path, body: &str, mtime: SystemTime) {
    fs::write(path, body).unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(mtime)
        .unwrap();
}

struct OneLog {
    tmp: TempDir,
    claude: PathBuf,
    codex: PathBuf,
    file: PathBuf,
}

impl OneLog {
    fn new(root: &str, name: &str) -> Self {
        let tmp = TempDir::new().unwrap();
        fs::create_dir(tmp.path().join(root)).unwrap();
        Self {
            claude: tmp.path().join("claude"),
            codex: tmp.path().join("codex"),
            file: tmp.path().join(root).join(name),
            tmp,
        }
    }

    fn opts(&self) -> IndexOptions<'_> {
        IndexOptions::incremental(&self.claude, &self.codex)
    }

    fn rebuild_opts(&self) -> IndexOptions<'_> {
        IndexOptions {
            force: true,
            ..self.opts()
        }
    }
}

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

fn scan_and_chunk(conn: &mut Connection, opts: &IndexOptions, embed_capable: bool) -> IndexStats {
    let stats = index_from_dirs(conn, opts, embed_capable).unwrap();
    index_chunks(conn).unwrap();
    stats
}

fn counts_of_an_index_and_chunk_pass(
    conn: &mut Connection,
    opts: &IndexOptions,
    embed_capable: bool,
) -> serde_json::Value {
    let observer = Observer::default();
    index_from_dirs_observed(conn, opts, embed_capable, &observer).unwrap();
    index_chunks_observed(conn, &observer).unwrap();
    observer.snapshot()["counts"].clone()
}

const MESSAGES_BY_SESSION: &str =
    "SELECT json_array(session_id, text) FROM messages ORDER BY session_id, rowid";
const RANGE_MATCHES_ROWIDS: &str = "SELECT json_array(s.session_id, \
     s.message_rowid_lo = min(m.rowid) AND s.message_rowid_hi = max(m.rowid)) FROM sessions s \
     JOIN messages m ON m.session_id = s.session_id GROUP BY s.session_id ORDER BY s.session_id";

#[test]
fn a_changed_log_loses_only_its_own_messages_inside_the_rowid_range_its_session_stores() {
    let (_db_dir, mut conn) = setup_test_db();
    let log = OneLog::new("claude", "s.jsonl");
    let other = log.file.with_file_name("t.jsonl");
    let t0 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    rewrite_with_mtime(&log.file, FRESHNESS_QUESTION, t0);
    rewrite_with_mtime(
        &other,
        r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"other question"}}"#,
        t0,
    );
    scan_and_chunk(&mut conn, &log.opts(), true);
    conn.execute_batch(
        "UPDATE sessions SET message_rowid_lo = (SELECT min(rowid) FROM messages),
             message_rowid_hi = (SELECT max(rowid) FROM messages) WHERE session_id = 's'",
    )
    .unwrap();

    rewrite_with_mtime(
        &log.file,
        &format!("{FRESHNESS_QUESTION}{FRESHNESS_ANSWER}"),
        t0 + Duration::from_secs(10),
    );
    assert_eq!(
        index_from_dirs(&mut conn, &log.opts(), true)
            .unwrap()
            .indexed,
        1
    );

    assert_eq!(
        collect_strings(&conn, MESSAGES_BY_SESSION),
        [
            r#"["s","original question"]"#,
            r#"["s","appended answer"]"#,
            r#"["t","other question"]"#
        ]
    );
    assert_eq!(
        collect_strings(&conn, RANGE_MATCHES_ROWIDS),
        [r#"["s",1]"#, r#"["t",1]"#]
    );
}

#[test]
fn a_changed_log_whose_session_row_has_no_rowid_range_still_loses_its_old_messages() {
    let (_db_dir, mut conn) = setup_test_db();
    let log = OneLog::new("claude", "s.jsonl");
    let t0 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    rewrite_with_mtime(&log.file, FRESHNESS_QUESTION, t0);
    index_from_dirs(&mut conn, &log.opts(), true).unwrap();
    conn.execute_batch("UPDATE sessions SET message_rowid_lo = NULL, message_rowid_hi = NULL")
        .unwrap();

    rewrite_with_mtime(
        &log.file,
        &format!("{FRESHNESS_QUESTION}{FRESHNESS_ANSWER}"),
        t0 + Duration::from_secs(10),
    );
    index_from_dirs(&mut conn, &log.opts(), true).unwrap();

    assert_eq!(
        collect_strings(&conn, MESSAGES_BY_SESSION),
        [r#"["s","original question"]"#, r#"["s","appended answer"]"#]
    );
    assert_eq!(collect_strings(&conn, RANGE_MATCHES_ROWIDS), [r#"["s",1]"#]);
}

#[test]
fn a_log_reduced_to_metadata_stores_an_empty_message_range() {
    let (_db_dir, mut conn) = setup_test_db();
    let log = OneLog::new("claude", "s.jsonl");
    let t0 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    rewrite_with_mtime(&log.file, FRESHNESS_QUESTION, t0);
    index_from_dirs(&mut conn, &log.opts(), true).unwrap();

    rewrite_with_mtime(
        &log.file,
        CLAUDE_METADATA_ONLY,
        t0 + Duration::from_secs(10),
    );
    index_from_dirs(&mut conn, &log.opts(), true).unwrap();

    assert!(collect_strings(&conn, "SELECT text FROM messages").is_empty());
    assert_eq!(
        collect_strings(
            &conn,
            "SELECT json_array(session_id, message_rowid_lo, message_rowid_hi) FROM sessions"
        ),
        [r#"["s",1,0]"#]
    );
}

#[test]
fn a_log_rewritten_under_another_session_id_loses_the_messages_of_the_session_it_held() {
    let (_db_dir, mut conn) = setup_test_db();
    let log = OneLog::new("codex", "rollout-test.jsonl");
    let t0 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    rewrite_with_mtime(&log.file, SESSION_A_LOG, t0);
    index_from_dirs(&mut conn, &log.opts(), true).unwrap();
    rewrite_with_mtime(
        &log.file,
        concat!(
            r#"{"type":"session_meta","payload":{"id":"session-b","source":"exec"}}"#,
            "\n",
            r#"{"type":"response_item","payload":{"role":"user","content":"other question"}}"#,
        ),
        t0 + Duration::from_secs(10),
    );

    index_from_dirs(&mut conn, &log.opts(), true).unwrap();

    assert_eq!(
        collect_strings(&conn, MESSAGES_BY_SESSION),
        [r#"["session-b","other question"]"#]
    );
    assert_eq!(
        collect_strings(&conn, "SELECT session_id FROM sessions"),
        ["session-b"]
    );
}

const SESSION_A_LOG: &str = concat!(
    r#"{"type":"session_meta","payload":{"id":"session-a","source":"exec"}}"#,
    "\n",
    r#"{"type":"response_item","payload":{"role":"user","content":"original question"}}"#,
);
fn index_claude_log_with_parser<'c>(
    conn: &'c mut Connection,
    file: &Path,
    parse: impl FnOnce(&Path, Source) -> Result<Option<ParseResult>>,
) -> Transaction<'c> {
    let existing = load_existing_sessions(conn).unwrap();
    let tx = conn.transaction().unwrap();
    let ctx = IndexContext {
        tx: &tx,
        existing: &existing,
        force: false,
        embedded_sessions: EmbeddedSessions::Reembeddable,
    };
    index_file_with_parser(&ctx, file, &Source::Claude, parse).unwrap();
    tx
}

#[test]
fn append_around_parsing_is_retried_and_unchanged_body_is_not_parsed() {
    #[derive(Debug, Clone, Copy)]
    enum AppendAt {
        BeforeRead,
        AfterRead,
        BeforeCommit,
    }
    use AppendAt::*;

    let appended = format!("{FRESHNESS_QUESTION}{FRESHNESS_ANSWER}");
    for timing in [BeforeRead, AfterRead, BeforeCommit] {
        let (_db, mut conn) = setup_test_db();
        let log = OneLog::new("claude", "s.jsonl");
        fs::write(&log.file, FRESHNESS_QUESTION).unwrap();
        let mtime = fs::metadata(&log.file).unwrap().modified().unwrap();
        let append = || rewrite_with_mtime(&log.file, &appended, mtime);
        let tx = index_claude_log_with_parser(&mut conn, &log.file, |path, source| {
            if matches!(timing, BeforeRead) {
                append();
            }
            let parsed = parse_session_including_empty(path, source);
            if matches!(timing, AfterRead) {
                append();
            }
            parsed
        });
        if matches!(timing, BeforeCommit) {
            append();
        }
        tx.commit().unwrap();
        index_chunks(&mut conn).unwrap();

        let final_text = ["original question", "appended answer"];
        let first_read = match timing {
            BeforeRead => &final_text[..],
            AfterRead | BeforeCommit => &final_text[..1],
        };
        let messages = "SELECT text FROM messages ORDER BY rowid";
        assert_eq!(collect_strings(&conn, messages), first_read, "{timing:?}");
        let retried = scan_and_chunk(&mut conn, &log.opts(), true);
        assert_eq!(retried.indexed, 1, "{timing:?}");
        assert_eq!(collect_strings(&conn, messages), final_text, "{timing:?}");
        let counts = counts_of_an_index_and_chunk_pass(&mut conn, &log.opts(), true);
        assert_eq!(counts["files_updated"], 0, "{timing:?}");
        assert_eq!(counts["files_unchanged"], 1, "{timing:?}");
    }
}

const FRESHNESS_SAME_SIZE_QUESTION: &str = concat!(
    r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"modified question"}}"#,
    "\n",
);

#[test]
fn same_size_rewrite_while_a_log_is_read_is_indexed_by_the_next_run() {
    assert_eq!(
        FRESHNESS_SAME_SIZE_QUESTION.len(),
        FRESHNESS_QUESTION.len(),
        "precondition: the rewrite keeps the byte length"
    );
    let (_db_dir, mut conn) = setup_test_db();
    let log = OneLog::new("claude", "s.jsonl");
    let t0 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    rewrite_with_mtime(&log.file, FRESHNESS_QUESTION, t0);
    index_claude_log_with_parser(&mut conn, &log.file, |path, source| {
        let parsed = parse_session_including_empty(path, source);
        rewrite_with_mtime(
            path,
            FRESHNESS_SAME_SIZE_QUESTION,
            t0 + Duration::from_micros(500),
        );
        parsed
    })
    .commit()
    .unwrap();
    index_chunks(&mut conn).unwrap();
    assert_eq!(
        fs::metadata(&log.file).unwrap().modified().unwrap(),
        t0 + Duration::from_micros(500),
        "precondition: the file system keeps a submillisecond mtime"
    );
    assert_eq!(
        collect_strings(&conn, "SELECT text FROM messages"),
        ["original question"],
        "precondition: the read finished before the rewrite"
    );

    assert_eq!(
        index_from_dirs(&mut conn, &log.opts(), true)
            .unwrap()
            .indexed,
        1
    );
    index_chunks(&mut conn).unwrap();
    assert_eq!(
        collect_strings(&conn, "SELECT text FROM messages"),
        ["modified question"]
    );
    assert_eq!(
        collect_strings(&conn, "SELECT content FROM qa_chunks"),
        ["modified question"]
    );
    let counts = counts_of_an_index_and_chunk_pass(&mut conn, &log.opts(), true);
    assert_eq!(counts["files_updated"], 0);
    assert_eq!(counts["files_unchanged"], 1);
}

#[test]
fn a_session_without_a_stored_size_preserves_embeddings_and_retries_until_model_returns() {
    let db_dir = TempDir::new().unwrap();
    let db_path = db_dir.path().join("index.db");
    let mut conn = open_db(&db_path).unwrap();
    let root = TempDir::new().unwrap();
    let file = root.path().join("s.jsonl");
    fs::write(&file, FRESHNESS_QUESTION).unwrap();
    let mtime = fs::metadata(&file).unwrap().modified().unwrap();
    let absent = root.path().join("absent");
    let opts = IndexOptions::incremental(root.path(), &absent);
    scan_and_chunk(&mut conn, &opts, true);
    assert_eq!(embed_test_chunks(&mut conn), 1);
    let snapshot = |conn: &Connection| {
        [
            collect_strings(
                conn,
                "SELECT json_array(session_id, mtime, chunks_indexed, files_scanned) FROM sessions",
            ),
            collect_strings(conn, "SELECT json_array(rowid, text) FROM messages"),
            collect_strings(
                conn,
                "SELECT json_array(id, content, src_rowid_lo, src_rowid_hi) FROM qa_chunks",
            ),
            collect_strings(
                conn,
                "SELECT json_array(rowid, chunk_id, hex(embedding)) FROM vec_chunks",
            ),
        ]
    };
    let before = snapshot(&conn);
    conn.execute_batch("UPDATE sessions SET file_size = NULL;")
        .unwrap();
    drop(conn);
    rewrite_with_mtime(
        &file,
        &format!("{FRESHNESS_QUESTION}{FRESHNESS_ANSWER}"),
        mtime,
    );

    let mut conn = open_db(&db_path).unwrap();
    let first = scan_and_chunk(&mut conn, &opts, false);
    assert_eq!((first.indexed, first.preserved_embedded), (0, 1));
    assert_eq!(snapshot(&conn), before);
    drop(conn);

    let mut conn = open_db(&db_path).unwrap();
    let second = scan_and_chunk(&mut conn, &opts, false);
    assert_eq!((second.indexed, second.preserved_embedded), (0, 1));
    assert_eq!(snapshot(&conn), before);
    drop(conn);

    let mut conn = open_db(&db_path).unwrap();
    assert_eq!(index_from_dirs(&mut conn, &opts, true).unwrap().indexed, 1);
    index_chunks(&mut conn).unwrap();
    assert_eq!(
        collect_strings(&conn, "SELECT text FROM messages ORDER BY rowid"),
        ["original question", "appended answer"]
    );
    drop(conn);

    let mut conn = open_db(&db_path).unwrap();
    assert_eq!(index_from_dirs(&mut conn, &opts, true).unwrap().indexed, 0);
}

fn index_one_claude_session(content: &str) -> Option<String> {
    let (_dir, mut conn) = setup_test_db();
    let tmp = TempDir::new().unwrap();
    let claude_dir = tmp.path().join("claude_projects");
    fs::create_dir_all(&claude_dir).unwrap();
    let line = format!(
        r#"{{"type":"user","cwd":"/proj","message":{{"role":"user","content":{content:?}}},"timestamp":"2026-03-01T00:00:00Z"}}"#
    );
    fs::write(claude_dir.join("s.jsonl"), line).unwrap();
    let codex_dir = tmp.path().join("codex_sessions");
    index_from_dirs(
        &mut conn,
        &IndexOptions::incremental(&claude_dir, &codex_dir),
        true,
    )
    .unwrap();
    conn.query_row("SELECT session_type FROM sessions", [], |r| r.get(0))
        .unwrap()
}

#[test]
fn slash_command_first_turn_is_stored_as_automated_and_human_first_turn_as_interactive() {
    assert_eq!(
        index_one_claude_session("<command-message>clear</command-message>").as_deref(),
        Some("automated"),
        "a slash-command first turn must be tagged automated"
    );
    assert_eq!(
        index_one_claude_session("how do I implement authentication").as_deref(),
        Some("interactive"),
        "a human first turn must be tagged interactive"
    );
}

#[test]
fn a_new_codex_log_in_an_already_indexed_day_directory_is_indexed_on_the_next_run() {
    let (_dir, mut conn) = setup_test_db();
    let tmp = TempDir::new().unwrap();
    let claude_dir = tmp.path().join("claude_projects");
    fs::create_dir_all(&claude_dir).unwrap();
    let codex_dir = tmp.path().join("codex_sessions");
    let day_dir = codex_dir.join("2026/04/27");
    fs::create_dir_all(&day_dir).unwrap();

    let s1 = r#"{"timestamp":"2026-04-27T00:00:00Z","type":"session_meta","payload":{"id":"codex-s1","cwd":"/proj"}}
{"timestamp":"2026-04-27T00:00:01Z","type":"response_item","payload":{"role":"user","content":[{"type":"input_text","text":"first codex session"}]}}"#;
    fs::write(day_dir.join("s1.jsonl"), s1).unwrap();

    let stats1 = index_from_dirs(
        &mut conn,
        &IndexOptions::incremental(&claude_dir, &codex_dir),
        true,
    )
    .unwrap();
    assert_eq!(stats1.indexed, 1);
    index_chunks(&mut conn).unwrap();

    let s2 = r#"{"timestamp":"2026-04-27T00:00:00Z","type":"session_meta","payload":{"id":"codex-s2","cwd":"/proj"}}
{"timestamp":"2026-04-27T00:00:01Z","type":"response_item","payload":{"role":"user","content":[{"type":"input_text","text":"second codex session"}]}}"#;
    fs::write(day_dir.join("s2.jsonl"), s2).unwrap();

    let stats2 = index_from_dirs(
        &mut conn,
        &IndexOptions::incremental(&claude_dir, &codex_dir),
        true,
    )
    .unwrap();
    assert_eq!(
        stats2.indexed, 1,
        "a new session in an existing deep dir must be indexed (parent mtime unchanged)"
    );
    assert_eq!(stats2.total_sessions, 2);
}

fn seed_claude_and_codex(conn: &mut Connection) -> (TempDir, PathBuf, PathBuf) {
    let tmp = TempDir::new().unwrap();
    let claude_dir = tmp.path().join("claude_projects");
    fs::create_dir_all(&claude_dir).unwrap();
    fs::write(
            claude_dir.join("c.jsonl"),
            r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"claude turn"},"timestamp":"2026-03-01T00:00:00Z"}"#,
        )
        .unwrap();
    let codex_dir = tmp.path().join("codex_sessions");
    let day_dir = codex_dir.join("2026/04/27");
    fs::create_dir_all(&day_dir).unwrap();
    fs::write(
            day_dir.join("s1.jsonl"),
            "{\"timestamp\":\"2026-04-27T00:00:00Z\",\"type\":\"session_meta\",\"payload\":{\"id\":\"codex-s1\",\"cwd\":\"/proj\"}}\n{\"timestamp\":\"2026-04-27T00:00:01Z\",\"type\":\"response_item\",\"payload\":{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"codex turn\"}]}}",
        )
        .unwrap();
    let stats = index_from_dirs(
        conn,
        &IndexOptions::incremental(&claude_dir, &codex_dir),
        true,
    )
    .unwrap();
    assert_eq!(stats.total_sessions, 2, "seed should index both sessions");
    (tmp, claude_dir, codex_dir)
}

fn skipped_roots(stats: &IndexStats) -> Vec<(Source, SkippedReason, usize)> {
    stats
        .skipped_roots
        .iter()
        .map(|s| (s.source, s.reason, s.preserved_sessions))
        .collect()
}

fn assert_deleted_log_cleanup(force: bool) {
    for codex_missing in [false, true] {
        let (_db, mut conn) = setup_test_db();
        let (tmp, claude, codex) = embedded_claude_and_codex_sessions(&mut conn);
        let before = codex_session_rows(&conn);
        assert_eq!(session_ids(&conn), ["c", "s1"]);
        fs::remove_file(claude.join("c.jsonl")).unwrap();
        if codex_missing {
            fs::rename(&codex, tmp.path().join("hidden")).unwrap();
        }
        let opts = IndexOptions {
            force,
            ..IndexOptions::incremental(&claude, &codex)
        };
        let stats = index_from_dirs(&mut conn, &opts, true).unwrap();
        assert_eq!(stats.total_sessions, 1);
        assert_eq!(session_ids(&conn), ["s1"]);
        assert_eq!(
            collect_strings(&conn, "SELECT DISTINCT session_id FROM messages"),
            ["s1"]
        );
        let skipped = (Source::Codex, SkippedReason::AllRootsMissing, 1);
        assert_eq!(
            skipped_roots(&stats),
            codex_missing.then_some(skipped).as_slice()
        );
        if force && !codex_missing {
            // Rebuild has invalidated the live sibling's chunks. The chunk stage runs later.
            for table in ["qa_chunks", "vec_chunks", "session_files"] {
                assert_eq!(
                    query_i64(&conn, &format!("SELECT COUNT(*) FROM {table}")),
                    0,
                    "{table}"
                );
            }
        } else {
            assert_only_the_unchanged_codex_session_remains(&conn, &before);
        }
    }
}

#[test]
fn deleting_a_log_under_a_fully_read_root_removes_its_session_messages_chunks_embeddings_and_touched_files()
 {
    assert_deleted_log_cleanup(false);
}

#[test]
fn rebuild_removes_the_session_of_a_log_deleted_under_a_fully_read_root() {
    assert_deleted_log_cleanup(true);
}

#[cfg(unix)]
#[test]
fn unreadable_codex_subdirectory_keeps_every_session_and_reports_only_unseen_ones_as_preserved() {
    use std::os::unix::fs::PermissionsExt;

    let (_dir, mut conn) = setup_test_db();
    let (_tmp, claude_dir, codex_dir) = seed_claude_and_codex(&mut conn);
    fs::write(
        codex_dir.join("top.jsonl"),
        concat!(
            r#"{"timestamp":"2026-05-01T00:00:00Z","type":"session_meta","payload":{"id":"codex-top","cwd":"/proj"}}"#,
            "\n",
            r#"{"timestamp":"2026-05-01T00:00:01Z","type":"response_item","payload":{"role":"user","content":[{"type":"input_text","text":"codex top turn"}]}}"#,
        ),
    )
    .unwrap();
    let opts = IndexOptions::incremental(&claude_dir, &codex_dir);
    index_from_dirs(&mut conn, &opts, true).unwrap();

    let locked_subdir = codex_dir.join("2026");
    let permissions = fs::metadata(&locked_subdir).unwrap().permissions();
    fs::set_permissions(&locked_subdir, fs::Permissions::from_mode(0o000)).unwrap();
    let stats = index_from_dirs(&mut conn, &opts, true);
    let (_empty_db, mut empty) = setup_test_db();
    let no_history = index_from_dirs(&mut empty, &opts, true);
    fs::set_permissions(&locked_subdir, permissions).unwrap();
    assert_eq!(
        skipped_roots(&no_history.unwrap()),
        [(Source::Codex, SkippedReason::IncompleteEnumeration, 0)]
    );
    let stats = stats.unwrap();

    assert_eq!(stats.total_sessions, 3, "the unseen s1 session is kept");
    assert_eq!(
        skipped_roots(&stats),
        [(Source::Codex, SkippedReason::IncompleteEnumeration, 1)],
        "only the unseen s1 session counts as preserved; the re-read top session does not"
    );
}

fn embedded_claude_and_codex_sessions(conn: &mut Connection) -> (TempDir, PathBuf, PathBuf) {
    let seeded = seed_claude_and_codex(conn);
    index_chunks(conn).unwrap();
    assert_eq!(embed_test_chunks(conn), 2);
    seed_session_file(conn, "c", "/proj/c.rs");
    seed_session_file(conn, "s1", "/proj/s1.rs");
    seeded
}

fn codex_session_rows(conn: &Connection) -> [Vec<String>; 5] {
    [
        "SELECT json_array(session_id, source, file_path, project, slug, timestamp, mtime, file_size, session_type, files_scanned, chunks_indexed) FROM sessions WHERE session_id = 's1'",
        "SELECT json_array(rowid, role, text) FROM messages WHERE session_id = 's1' ORDER BY rowid",
        "SELECT json_array(id, content, timestamp, src_rowid_lo, src_rowid_hi, generation) FROM qa_chunks WHERE session_id = 's1' ORDER BY id",
        "SELECT json_array(rowid, chunk_id, sub_idx, hex(embedding)) FROM vec_chunks WHERE chunk_id IN (SELECT id FROM qa_chunks WHERE session_id = 's1') ORDER BY rowid",
        "SELECT path FROM session_files WHERE session_id = 's1' ORDER BY path",
    ]
    .map(|sql| collect_strings(conn, sql))
}

fn assert_only_the_unchanged_codex_session_remains(conn: &Connection, before: &[Vec<String>; 5]) {
    assert_eq!(codex_session_rows(conn), *before);
    assert_eq!(
        collect_strings(conn, "SELECT DISTINCT session_id FROM messages"),
        ["s1"]
    );
    assert_eq!(
        collect_strings(conn, "SELECT DISTINCT session_id FROM qa_chunks"),
        ["s1"]
    );
    assert_eq!(
        collect_strings(conn, "SELECT DISTINCT session_id FROM session_files"),
        ["s1"]
    );
    let vectors = query_i64(conn, "SELECT COUNT(*) FROM vec_chunks");
    assert_eq!(vectors, 1);
}

// The second pass must preserve the same sibling rows and report the same diagnostics.
fn assert_replacement_without_messages(
    prepare: impl FnOnce(&Path) -> Option<FileParseDiagnostics>,
) {
    let (_dir, mut conn) = setup_test_db();
    let (_tmp, claude, codex) = embedded_claude_and_codex_sessions(&mut conn);
    let before = codex_session_rows(&conn);
    fs::remove_file(claude.join("c.jsonl")).unwrap();
    let diagnostic = prepare(&claude.join("fresh.jsonl"));
    for _ in 0..2 {
        let stats = index_from_dirs(
            &mut conn,
            &IndexOptions::incremental(&claude, &codex),
            false,
        )
        .unwrap();
        assert_eq!((stats.indexed, stats.total_sessions), (0, 1));
        assert_only_the_unchanged_codex_session_remains(&conn, &before);
        assert!(stats.skipped_roots.is_empty());
        index_chunks(&mut conn).unwrap();
        assert_reported_diagnostics(&stats.parse_diagnostics, &conn, diagnostic.as_slice());
    }
}

#[test]
fn deleted_claude_log_replaced_by_an_empty_log_is_removed_without_touching_the_codex_session() {
    assert_replacement_without_messages(|path| {
        fs::write(path, "").unwrap();
        None
    });
}

#[test]
fn deleted_claude_log_replaced_by_an_invalid_log_is_removed_without_touching_the_codex_session() {
    assert_replacement_without_messages(|path| {
        fs::write(path, "invalid JSON\n").unwrap();
        Some(diagnostic(
            path,
            Source::Claude,
            ONE_INVALID_JSON_LINE,
            false,
        ))
    });
}

#[cfg(unix)]
#[test]
fn deleted_claude_log_replaced_by_an_unreadable_log_is_removed_and_the_read_failure_is_reported() {
    assert_replacement_without_messages(|path| {
        use std::os::unix::fs::PermissionsExt;
        fs::write(path, "").unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o000)).unwrap();
        Some(diagnostic(path, Source::Claude, NO_LINE_ERRORS, true))
    });
}

#[test]
fn codex_session_nested_past_the_depth_limit_is_kept_and_reported_while_a_deleted_claude_log_is_removed()
 {
    let (_dir, mut conn) = setup_test_db();
    let (_tmp, claude_dir, codex_dir) = embedded_claude_and_codex_sessions(&mut conn);
    let before = codex_session_rows(&conn);
    let too_deep =
        codex_dir.join("nested/nested/nested/nested/nested/nested/nested/nested/nested/nested");
    fs::create_dir_all(&too_deep).unwrap();
    fs::rename(
        codex_dir.join("2026/04/27/s1.jsonl"),
        too_deep.join("s1.jsonl"),
    )
    .unwrap();
    fs::write(codex_dir.join("empty.jsonl"), "").unwrap();
    fs::remove_file(claude_dir.join("c.jsonl")).unwrap();
    fs::write(claude_dir.join("fresh.jsonl"), "").unwrap();
    let opts = IndexOptions::incremental(&claude_dir, &codex_dir);

    for _ in 0..2 {
        let stats = scan_and_chunk(&mut conn, &opts, false);
        assert_eq!((stats.indexed, stats.total_sessions), (0, 1));
        assert_only_the_unchanged_codex_session_remains(&conn, &before);
        assert_eq!(
            skipped_roots(&stats),
            [(Source::Codex, SkippedReason::IncompleteEnumeration, 1)]
        );
        assert_reported_diagnostics(&stats.parse_diagnostics, &conn, &[]);
    }
}

#[test]
fn complete_scan_preserves_sessions_with_unknown_source() {
    let (_dir, mut conn) = setup_test_db();
    seed_session(&conn, "unknown");
    conn.execute("UPDATE sessions SET source = 'unknown'", [])
        .unwrap();
    let root = TempDir::new().unwrap();
    let stats = index_from_dirs(
        &mut conn,
        &IndexOptions::incremental(root.path(), root.path()),
        true,
    )
    .unwrap();
    assert_eq!(stats.total_sessions, 1);
    assert_eq!(
        collect_strings(&conn, "SELECT session_id FROM sessions"),
        ["unknown"]
    );
}

fn rebuild_from_roots(conn: &mut Connection, claude: &Path, codex: &Path) -> IndexStats {
    let mut opts = IndexOptions::incremental(claude, codex);
    opts.force = true;
    index_from_dirs(conn, &opts, true).unwrap()
}

#[test]
fn rebuild_with_a_missing_codex_root_keeps_its_session_and_embeddings_and_reports_it() {
    let (_dir, mut conn) = setup_test_db();
    let (tmp, claude, _) = embedded_claude_and_codex_sessions(&mut conn);
    let before = codex_session_rows(&conn);
    let stats = rebuild_from_roots(&mut conn, &claude, &tmp.path().join("missing_codex"));
    assert_eq!(stats.total_sessions, 2);
    assert_eq!(
        skipped_roots(&stats),
        [(Source::Codex, SkippedReason::AllRootsMissing, 1)]
    );
    assert_eq!(codex_session_rows(&conn), before);
    assert_eq!(
        query_i64(
            &conn,
            "SELECT COUNT(*) FROM qa_chunks WHERE session_id = 'c'"
        ),
        0
    );
}

#[test]
fn rebuild_with_every_root_missing_keeps_all_sessions_and_embeddings() {
    let (_dir, mut conn) = setup_test_db();
    let (tmp, _, _) = embedded_claude_and_codex_sessions(&mut conn);
    let before = stored_session_rows(&conn);
    let claude = tmp.path().join("missing_claude");
    let codex = tmp.path().join("missing_codex");
    let (_empty_db, mut empty) = setup_test_db();
    assert!(
        rebuild_from_roots(&mut empty, &claude, &codex)
            .skipped_roots
            .is_empty()
    );
    let stats = rebuild_from_roots(&mut conn, &claude, &codex);
    assert_eq!(stats.total_sessions, 2);
    assert_eq!(
        skipped_roots(&stats),
        [
            (Source::Claude, SkippedReason::AllRootsMissing, 1),
            (Source::Codex, SkippedReason::AllRootsMissing, 1)
        ]
    );
    assert_eq!(stored_session_rows(&conn), before);
}

struct CollidingLogs {
    _tmp: TempDir,
    claude_dir: PathBuf,
    codex_dir: PathBuf,
    original: PathBuf,
    replacement: PathBuf,
}

impl CollidingLogs {
    fn opts(&self) -> IndexOptions<'_> {
        IndexOptions::incremental(&self.claude_dir, &self.codex_dir)
    }
}

fn embedded_session_and_a_log_reusing_its_id(conn: &mut Connection) -> CollidingLogs {
    let tmp = TempDir::new().unwrap();
    let claude_dir = tmp.path().join("claude");
    fs::create_dir_all(claude_dir.join("a")).unwrap();
    fs::create_dir_all(claude_dir.join("b")).unwrap();
    let logs = CollidingLogs {
        claude_dir: claude_dir.clone(),
        codex_dir: tmp.path().join("codex"),
        original: claude_dir.join("a/collision.jsonl"),
        replacement: claude_dir.join("b/collision.jsonl"),
        _tmp: tmp,
    };
    fs::write(
        &logs.original,
        concat!(
            r#"{"type":"user","message":{"role":"user","content":"original question"},"timestamp":"2026-03-01T00:00:00Z"}"#,
            "\ninvalid JSON\n",
        ),
    )
    .unwrap();
    assert_eq!(
        index_from_dirs(conn, &logs.opts(), true).unwrap().indexed,
        1
    );
    assert_eq!(index_chunks(conn).unwrap().chunks_created, 1);
    assert_eq!(embed_test_chunks(conn), 1);
    seed_session_file(conn, "collision", "/proj/original.rs");
    fs::write(
        &logs.replacement,
        r#"{"type":"user","message":{"role":"user","content":"replacement question"},"timestamp":"2026-03-02T00:00:00Z"}"#,
    )
    .unwrap();
    logs
}

fn stored_session_rows(conn: &Connection) -> [Vec<String>; 5] {
    [
        "SELECT json_array(session_id, file_path, mtime, file_size, chunks_indexed, files_scanned) FROM sessions ORDER BY session_id",
        "SELECT json_array(rowid, session_id, role, text) FROM messages ORDER BY rowid",
        "SELECT json_array(id, session_id, content, timestamp, src_rowid_lo, src_rowid_hi) FROM qa_chunks ORDER BY id",
        "SELECT json_array(rowid, chunk_id, sub_idx, hex(embedding)) FROM vec_chunks ORDER BY rowid",
        "SELECT json_array(session_id, path) FROM session_files ORDER BY session_id, path",
    ]
    .map(|sql| collect_strings(conn, sql))
}

fn assert_the_session_holds_only_the_replacement(conn: &mut Connection, replacement: &Path) {
    assert_eq!(
        collect_strings(conn, "SELECT file_path FROM sessions"),
        [replacement.to_str().unwrap()]
    );
    assert_eq!(
        collect_strings(conn, "SELECT text FROM messages ORDER BY rowid"),
        ["replacement question"]
    );
    let vectors = query_i64(conn, "SELECT COUNT(*) FROM vec_chunks");
    assert_eq!(vectors, 0, "the old embedding is removed");
    assert!(
        collect_strings(conn, "SELECT path FROM session_files").is_empty(),
        "the old touched file is removed"
    );
    assert_eq!(
        index_chunks(conn).unwrap().chunks_created,
        0,
        "indexing the replacement already reconciled its chunks"
    );
    assert_eq!(
        collect_strings(conn, "SELECT content FROM qa_chunks"),
        ["replacement question"]
    );
}

fn assert_embedded_id_takeover(remove_original: bool) {
    let (_dir, mut conn) = setup_test_db();
    let logs = embedded_session_and_a_log_reusing_its_id(&mut conn);
    let before = stored_session_rows(&conn);
    let diagnostic = diagnostic(&logs.original, Source::Claude, ONE_INVALID_JSON_LINE, false);
    if remove_original {
        fs::remove_file(&logs.original).unwrap();
    }

    for _ in 0..2 {
        let stats = index_from_dirs(&mut conn, &logs.opts(), false).unwrap();
        assert_eq!(
            (
                stats.indexed,
                stats.preserved_embedded,
                stats.total_sessions
            ),
            (0, 1, 1)
        );
        index_chunks(&mut conn).unwrap();
        assert_reported_diagnostics(
            &stats.parse_diagnostics,
            &conn,
            slice::from_ref(&diagnostic),
        );
        assert_eq!(stored_session_rows(&conn), before);
    }
    let resumed = index_from_dirs(&mut conn, &logs.opts(), true).unwrap();
    assert_eq!(
        (
            resumed.indexed,
            resumed.preserved_embedded,
            resumed.total_sessions
        ),
        (1, 0, 1)
    );
    assert_the_session_holds_only_the_replacement(&mut conn, &logs.replacement);
    let expected = (!remove_original).then_some(diagnostic);
    assert_reported_diagnostics(&resumed.parse_diagnostics, &conn, expected.as_slice());

    if !remove_original {
        fs::remove_file(&logs.original).unwrap();
    }
    fs::remove_file(&logs.replacement).unwrap();
    let removed = index_from_dirs(&mut conn, &logs.opts(), false).unwrap();
    assert_eq!(removed.total_sessions, 0);
    index_chunks(&mut conn).unwrap();
    assert_reported_diagnostics(&removed.parse_diagnostics, &conn, &[]);
}

#[test]
fn log_reusing_an_embedded_session_id_waits_for_the_model_and_then_replaces_the_session() {
    assert_embedded_id_takeover(false);
}

#[test]
fn log_reusing_the_id_of_a_deleted_embedded_session_waits_for_the_model_and_then_replaces_it() {
    assert_embedded_id_takeover(true);
}

#[test]
fn session_log_nested_ten_directories_deep_is_not_indexed_and_its_root_is_reported_as_incompletely_read()
 {
    let (_dir, mut conn) = setup_test_db();
    let tmp = TempDir::new().unwrap();
    let claude_dir = tmp.path().join("claude_projects");
    let edge_dir = claude_dir.join("d0/d1/d2/d3/d4/d5/d6/d7/d8");
    let deep_dir = claude_dir.join("d0/d1/d2/d3/d4/d5/d6/d7/d8/d9");
    fs::create_dir_all(&deep_dir).unwrap();
    fs::write(claude_dir.join("shallow.jsonl"), FRESHNESS_QUESTION).unwrap();
    fs::write(edge_dir.join("edge.jsonl"), FRESHNESS_QUESTION).unwrap();
    fs::write(deep_dir.join("deep.jsonl"), FRESHNESS_QUESTION).unwrap();
    let absent_codex = tmp.path().join("codex_sessions");

    let stats = index_from_dirs(
        &mut conn,
        &IndexOptions::incremental(&claude_dir, &absent_codex),
        true,
    )
    .unwrap();

    assert_eq!(
        collect_strings(&conn, "SELECT session_id FROM sessions ORDER BY session_id"),
        ["edge", "shallow"],
        "a log nested nine directories deep is still indexed"
    );
    assert_eq!(
        skipped_roots(&stats),
        [(Source::Claude, SkippedReason::IncompleteEnumeration, 0)]
    );
}

#[cfg(unix)]
#[test]
fn symlinked_session_log_is_not_indexed_as_a_second_session() {
    use std::os::unix::fs::symlink;

    let (_dir, mut conn) = setup_test_db();
    let tmp = TempDir::new().unwrap();
    let claude_dir = tmp.path().join("claude_projects");
    fs::create_dir_all(&claude_dir).unwrap();
    let real = claude_dir.join("real.jsonl");
    fs::write(&real, FRESHNESS_QUESTION).unwrap();
    symlink(&real, claude_dir.join("link.jsonl")).unwrap();
    let absent_codex = tmp.path().join("codex_sessions");

    let stats = index_from_dirs(
        &mut conn,
        &IndexOptions::incremental(&claude_dir, &absent_codex),
        true,
    )
    .unwrap();

    assert_eq!((stats.indexed, stats.total_sessions), (1, 1));
    assert_eq!(
        collect_strings(&conn, "SELECT session_id FROM sessions"),
        ["real"]
    );
}

#[test]
fn unreadable_directory_entry_marks_the_root_incompletely_read_and_keeps_the_readable_logs() {
    use std::{io, iter};

    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("real.jsonl"), "{}").unwrap();

    let entries =
        iter::once(Err(io::Error::other("injected"))).chain(fs::read_dir(tmp.path()).unwrap());

    let mut files = Vec::new();
    let fully_read = collect_from_entries(entries, tmp.path(), &mut files, Source::Claude, 0);

    assert!(
        !fully_read,
        "a per-entry error must mark the tree as not fully enumerated"
    );
    assert_eq!(
        files.len(),
        1,
        "the readable jsonl is still collected despite the failed entry"
    );
    assert!(files[0].0.ends_with("real.jsonl"));
}

#[test]
fn a_session_chunked_to_nothing_is_not_chunked_again_after_a_reopen_until_its_log_gains_a_turn() {
    let (dir, mut conn) = setup_test_db();
    let log = OneLog::new("claude", "s1.jsonl");
    let answer = r#"{"type":"assistant","cwd":"/proj","message":{"role":"assistant","content":"hi there"},"timestamp":"2026-03-01T00:00:00Z"}"#;
    let question = r#"{"type":"user","message":{"role":"user","content":"hello"}}"#;
    fs::write(&log.file, answer).unwrap();
    let opts = log.opts();
    assert_eq!(index_from_dirs(&mut conn, &opts, true).unwrap().indexed, 1);
    let first = Observer::default();
    index_chunks_observed(&mut conn, &first).unwrap();
    assert_eq!(
        first.snapshot()["counts"],
        serde_json::json!({
            "chunks_created_committed": 0,
            "sessions_chunk_pending": 1,
            "sessions_chunk_remaining": 0,
            "sessions_chunked_committed": 1,
            "sessions_chunked_empty": 1,
        })
    );
    assert!(collect_strings(&conn, "SELECT content FROM qa_chunks").is_empty());

    drop(conn);
    let mut conn = open_db(&dir.path().join("test.db")).unwrap();
    assert_eq!(index_from_dirs(&mut conn, &opts, true).unwrap().indexed, 0);
    let (unchanged, lines) = recording();
    let stats = index_chunks_observed(&mut conn, &unchanged).unwrap();
    assert_eq!(
        (
            stats.message_scans,
            stats.message_batches,
            stats.messages_read
        ),
        (0, 0, 0),
        "performance guard (docs/audit/2026-09-20-chunk-index.md): a session already chunked to nothing costs no FTS scan, no body batch and no message read"
    );
    assert_eq!(
        stable_lines(&lines.borrow()),
        [
            "index: chunking: started (not yet complete)",
            "index: chunking: no pending sessions"
        ]
    );
    assert_eq!(
        unchanged.snapshot()["counts"],
        serde_json::json!({
            "chunks_created_committed": 0,
            "sessions_chunk_pending": 0,
            "sessions_chunk_remaining": 0,
            "sessions_chunked_committed": 0,
            "sessions_chunked_empty": 0,
        })
    );

    fs::write(&log.file, format!("{answer}\n{question}")).unwrap();
    assert_eq!(index_from_dirs(&mut conn, &opts, true).unwrap().indexed, 1);
    let appended = Observer::default();
    index_chunks_observed(&mut conn, &appended).unwrap();
    assert_eq!(
        appended.snapshot()["counts"],
        serde_json::json!({
            "chunks_created_committed": 1,
            "sessions_chunk_pending": 1,
            "sessions_chunk_remaining": 0,
            "sessions_chunked_committed": 1,
            "sessions_chunked_empty": 0,
        })
    );
    assert_eq!(
        collect_strings(&conn, "SELECT content FROM qa_chunks"),
        ["hello"]
    );
}

fn roots_with(vars: &[(&str, &str)]) -> SessionRoots {
    SessionRoots::resolve(Path::new("/home"), |key| {
        vars.iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| OsString::from(v))
    })
}

#[test]
fn claude_root_precedence_preserves_an_explicit_empty_override() {
    assert_eq!(roots_with(&[]).claude, Path::new("/home/.claude/projects"));
    assert_eq!(
        roots_with(&[("CLAUDE_CONFIG_DIR", "/config")]).claude,
        Path::new("/config/projects")
    );
    for dir in ["/custom", ""] {
        assert_eq!(
            roots_with(&[("CLAUDE_CONFIG_DIR", "/config"), ("RECALL_CLAUDE_DIR", dir)]).claude,
            Path::new(dir)
        );
    }
}

#[test]
fn codex_archive_default_follows_the_choice_of_live_root() {
    let resolve = |vars: &[(&str, &str)]| {
        let roots = roots_with(vars);
        (roots.codex, roots.archive)
    };
    let default = PathBuf::from("/home/.codex/sessions");
    let archive = Some(PathBuf::from("/archive"));
    assert_eq!(
        resolve(&[]),
        (
            default.clone(),
            Some("/home/.codex/archived_sessions".into())
        )
    );
    assert_eq!(
        resolve(&[("RECALL_CODEX_ARCHIVED_DIR", "")]),
        (default.clone(), None)
    );
    assert_eq!(
        resolve(&[("RECALL_CODEX_ARCHIVED_DIR", "/archive")]),
        (default, archive.clone())
    );
    assert_eq!(
        resolve(&[("RECALL_CODEX_DIR", "/live")]),
        ("/live".into(), None)
    );
    assert_eq!(
        resolve(&[
            ("RECALL_CODEX_DIR", "/live"),
            ("RECALL_CODEX_ARCHIVED_DIR", "/archive")
        ]),
        ("/live".into(), archive)
    );
}

#[test]
fn relative_and_empty_roots_preserve_their_stored_sessions() {
    let (_dir, mut conn) = setup_test_db();
    let (_tmp, _, codex) = seed_claude_and_codex(&mut conn);
    for root in [Path::new("src"), Path::new("")] {
        let opts = IndexOptions::incremental(root, &codex);
        let stats = index_from_dirs(&mut conn, &opts, true).unwrap();
        assert_eq!(
            skipped_roots(&stats),
            [(Source::Claude, SkippedReason::IncompleteEnumeration, 1)]
        );
        assert_eq!(
            collect_strings(&conn, "SELECT source FROM sessions ORDER BY source"),
            ["claude", "codex"]
        );
    }
}

fn seed_message(conn: &Connection, role: &str, text: &str) -> i64 {
    conn.execute(
        "INSERT INTO messages (session_id, role, text) VALUES ('s1', ?1, ?2)",
        rusqlite::params![role, text],
    )
    .unwrap();
    conn.query_row(
        "SELECT rowid FROM messages WHERE session_id = 's1' AND text = ?1",
        [text],
        |r| r.get(0),
    )
    .unwrap()
}

fn seed_legacy_chunk(conn: &Connection, id: i64, content: &str) {
    conn.execute(
        "INSERT INTO qa_chunks (id, session_id, content, timestamp) VALUES (?1, 's1', ?2, 0)",
        rusqlite::params![id, content],
    )
    .unwrap();
    let embedding = MockEmbedder::deterministic_vector(content);
    seed_chunk_vector(conn, id, 0, &embedding);
}

#[test]
fn legacy_ranges_are_backfilled_only_when_every_stored_chunk_matches_in_order() {
    for (stored, matches) in [
        (vec!["first", "q\na\nb"], true),
        (vec!["first"], false),
        (vec!["first", "q\na\nb", "extra"], false),
        (vec!["first", "q\na"], false),
        (vec!["q\na\nb", "first"], false),
    ] {
        let (_dir, mut conn) = setup_test_db();
        seed_session(&conn, "s1");
        let first = seed_message(&conn, "user", "first");
        let question = seed_message(&conn, "user", "q");
        seed_message(&conn, "assistant", "a");
        let last = seed_message(&conn, "assistant", "b");
        for (id, content) in (1..).zip(&stored) {
            seed_legacy_chunk(&conn, id, content);
        }
        let vectors = vector_rows_with_ids_and_generations(&conn);
        let count = backfill_rowid_ranges(&mut conn).unwrap();
        assert_eq!(count, usize::from(matches), "{stored:?}");
        let ranges = collect_strings(
            &conn,
            "SELECT json_array(src_rowid_lo, src_rowid_hi) FROM qa_chunks ORDER BY id",
        );
        let expected = if matches {
            vec![format!("[{first},{first}]"), format!("[{question},{last}]")]
        } else {
            vec!["[null,null]".to_owned(); stored.len()]
        };
        assert_eq!(ranges, expected, "{stored:?}");
        assert_eq!(vector_rows_with_ids_and_generations(&conn), vectors);
    }
}

#[test]
fn edit_and_write_file_paths_are_stored_as_touched_files_and_kept_out_of_messages_and_chunks() {
    let (_dir, mut conn) = setup_test_db();
    let tmp = TempDir::new().unwrap();
    let claude_dir = tmp.path().join("claude_projects");
    fs::create_dir_all(&claude_dir).unwrap();
    fs::write(
        claude_dir.join("edit_session.jsonl"),
        concat!(
            r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"please make the edits"},"timestamp":"2026-03-01T00:00:00Z"}"#,
            "\n",
            r#"{"type":"assistant","cwd":"/proj","message":{"role":"assistant","content":[{"type":"text","text":"doing the edits"},{"type":"tool_use","id":"t1","name":"Edit","input":{"file_path":"/proj/alpha_marker.rs","old_string":"x","new_string":"y"}},{"type":"tool_use","id":"t2","name":"Write","input":{"file_path":"/proj/beta_marker.rs","content":"filecontents"}}]},"timestamp":"2026-03-01T00:00:01Z"}"#,
        ),
    )
    .unwrap();
    let codex_dir = tmp.path().join("codex_sessions");

    index_from_dirs(
        &mut conn,
        &IndexOptions::incremental(&claude_dir, &codex_dir),
        true,
    )
    .unwrap();
    index_chunks(&mut conn).unwrap();

    assert_eq!(
        collect_strings(
            &conn,
            "SELECT session_id || ' ' || path FROM session_files ORDER BY path"
        ),
        [
            "edit_session /proj/alpha_marker.rs",
            "edit_session /proj/beta_marker.rs"
        ],
        "Edit and Write file_path values are stored as the session's touched files"
    );
    assert_eq!(
        collect_strings(&conn, "SELECT text FROM messages ORDER BY rowid"),
        ["please make the edits", "doing the edits"],
        "messages hold the text blocks only, not the tool_use inputs"
    );
    assert_eq!(
        collect_strings(&conn, "SELECT content FROM qa_chunks"),
        ["please make the edits\ndoing the edits"],
        "chunks hold the text blocks only, not the tool_use inputs"
    );
}

#[test]
fn touched_file_paths_that_are_empty_too_long_or_contain_a_newline_are_dropped() {
    let (_dir, mut conn) = setup_test_db();
    let tmp = TempDir::new().unwrap();
    let claude_dir = tmp.path().join("claude_projects");
    fs::create_dir_all(&claude_dir).unwrap();

    let long_path = format!("/proj/{}.rs", "a".repeat(100_000));
    let assistant = serde_json::json!({
        "type": "assistant",
        "cwd": "/proj",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "editing"},
                {"type": "tool_use", "id": "t1", "name": "Edit",
                 "input": {"file_path": "/proj/valid_control.rs", "old_string": "x", "new_string": "y"}},
                {"type": "tool_use", "id": "t2", "name": "Edit",
                 "input": {"file_path": "/proj/bad\nname.rs", "old_string": "x", "new_string": "y"}},
                {"type": "tool_use", "id": "t3", "name": "Write",
                 "input": {"file_path": long_path, "content": "z"}},
                {"type": "tool_use", "id": "t4", "name": "Edit",
                 "input": {"file_path": "", "old_string": "x", "new_string": "y"}}
            ]
        },
        "timestamp": "2026-03-01T00:00:01Z"
    });
    let user_line = r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"edit these files"},"timestamp":"2026-03-01T00:00:00Z"}"#;
    let contents = format!(
        "{}\n{}\n",
        user_line,
        serde_json::to_string(&assistant).unwrap()
    );
    fs::write(claude_dir.join("filter_session.jsonl"), contents).unwrap();
    let codex_dir = tmp.path().join("codex_sessions");

    index_from_dirs(
        &mut conn,
        &IndexOptions::incremental(&claude_dir, &codex_dir),
        true,
    )
    .unwrap();

    let paths = collect_strings(&conn, "SELECT path FROM session_files ORDER BY path");
    assert_eq!(
        paths,
        vec!["/proj/valid_control.rs".to_owned()],
        "only the valid file_path is kept; newline / over-length / empty are filtered"
    );
}

const LOG_THAT_EDITS_A_FILE: &str = concat!(
    r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"edit it"}}"#,
    "\n",
    r#"{"type":"assistant","cwd":"/proj","message":{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Edit","input":{"file_path":"/proj/edited.rs","old_string":"x","new_string":"y"}}]}}"#,
    "\n",
);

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
        conn.execute(
            "INSERT INTO sessions (session_id, source, file_path) VALUES (?1, ?2, ?3)",
            rusqlite::params![id, source, path(name).to_str().unwrap()],
        )
        .unwrap();
    }
    fs::write(path("unseen.jsonl"), LOG_THAT_EDITS_A_FILE).unwrap();
    fs::write(path("empty.jsonl"), "").unwrap();
    // A nameless Codex log is recognized before trying to decompress these bytes.
    fs::write(path(".jsonl.zst"), LOG_THAT_EDITS_A_FILE).unwrap();
    let mut inputs = HashSet::from([
        path("unreadable.jsonl"),
        path("empty.jsonl"),
        path(".jsonl.zst"),
    ]);
    let pending = "SELECT session_id FROM sessions WHERE files_scanned IS NULL ORDER BY session_id";
    let files = "SELECT session_id || ' ' || path FROM session_files ORDER BY session_id";
    assert_eq!(backfill_session_files(&mut conn, &inputs, None).unwrap(), 3);
    assert_eq!(collect_strings(&conn, pending), ["unreadable", "unseen"]);
    assert!(collect_strings(&conn, files).is_empty());
    assert_eq!(
        load_parse_diagnostics(&conn).unwrap(),
        [diagnostic(
            &path("unreadable.jsonl"),
            Source::Claude,
            NO_LINE_ERRORS,
            true
        )]
    );

    // Even discoverable, readable replacements for completed logs must not be read again.
    for (_, _, name) in rows {
        fs::write(path(name), LOG_THAT_EDITS_A_FILE).unwrap();
        inputs.insert(path(name));
    }
    for expected_marked in [2, 0] {
        assert_eq!(
            backfill_session_files(&mut conn, &inputs, None).unwrap(),
            expected_marked
        );
        assert!(collect_strings(&conn, pending).is_empty());
        assert!(load_parse_diagnostics(&conn).unwrap().is_empty());
        assert_eq!(
            collect_strings(&conn, files),
            ["unreadable /proj/edited.rs", "unseen /proj/edited.rs"]
        );
    }
}

#[cfg(unix)]
#[test]
fn settling_reports_the_read_error_the_file_backfill_records_in_the_same_run() {
    use std::os::unix::fs::PermissionsExt;

    let (_dir, mut conn) = setup_test_db();
    let log = OneLog::new("claude", "legacy.jsonl");
    fs::write(&log.file, LOG_THAT_EDITS_A_FILE).unwrap();
    let stats = index_from_dirs(&mut conn, &log.opts(), true).unwrap();
    conn.execute("UPDATE sessions SET files_scanned = NULL", [])
        .unwrap();
    fs::set_permissions(&log.file, fs::Permissions::from_mode(0o000)).unwrap();

    let settled = settle(&mut conn, &stats, &Observer::default()).unwrap();

    assert_eq!(
        settled.parse_diagnostics,
        [diagnostic(&log.file, Source::Claude, NO_LINE_ERRORS, true)]
    );
}

#[test]
fn a_failed_chunk_completion_rolls_back_the_whole_pass_and_the_next_pass_chunks_every_session() {
    let (_dir, mut conn) = setup_test_db();
    seed_session(&conn, "empty");
    seed_session(&conn, "s1");
    seed_message(&conn, "user", "question");
    conn.execute_batch(
        "CREATE TEMP TRIGGER fail_completion BEFORE UPDATE OF chunks_indexed ON sessions
         WHEN NEW.session_id = 's1'
         BEGIN SELECT RAISE(ABORT, 'injected completion failure'); END;",
    )
    .unwrap();
    let (observer, lines) = recording();

    let error = index_chunks_observed(&mut conn, &observer).err().unwrap();

    assert_eq!(error.to_string(), "injected completion failure");
    assert!(collect_strings(&conn, "SELECT content FROM qa_chunks").is_empty());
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
            "sessions_chunk_pending": 2,
            "sessions_chunk_remaining": 2,
            "sessions_chunked_committed": 0,
        })
    );

    conn.execute_batch("DROP TRIGGER fail_completion;").unwrap();
    let retry = Observer::default();
    index_chunks_observed(&mut conn, &retry).unwrap();
    assert_eq!(
        retry.snapshot()["counts"],
        serde_json::json!({
            "chunks_created_committed": 1,
            "sessions_chunk_pending": 2,
            "sessions_chunk_remaining": 0,
            "sessions_chunked_committed": 2,
            "sessions_chunked_empty": 1,
        }),
        "the empty session chunked before the failure is pending again"
    );
    assert_eq!(
        collect_strings(&conn, "SELECT content FROM qa_chunks"),
        ["question"]
    );
}

#[test]
fn chunk_pass_with_nothing_pending_reports_no_pending_sessions_and_zero_counts() {
    let (_dir, mut conn) = setup_test_db();
    let (observer, lines) = recording();

    let stats = index_chunks_observed(&mut conn, &observer).unwrap();

    assert_eq!(stats.chunks_created, 0);
    assert_eq!(
        stable_lines(&lines.borrow()),
        [
            "index: chunking: started (not yet complete)",
            "index: chunking: no pending sessions"
        ]
    );
    assert_eq!(
        observer.snapshot()["counts"],
        serde_json::json!({
            "chunks_created_committed": 0,
            "sessions_chunk_pending": 0,
            "sessions_chunk_remaining": 0,
            "sessions_chunked_committed": 0,
            "sessions_chunked_empty": 0,
        })
    );
}

#[test]
fn chunk_pass_with_pending_sessions_reports_its_stage_lines_and_counts_and_stores_each_chunk_with_its_message_range()
 {
    let (_dir, mut conn) = setup_test_db();
    seed_session(&conn, "empty");
    seed_session(&conn, "empty2");
    seed_session(&conn, "s1");
    conn.execute(
        "UPDATE sessions SET timestamp = 1234 WHERE session_id = 's1'",
        [],
    )
    .unwrap();
    seed_message(&conn, "user", "question");
    seed_message(&conn, "unknown-role", "dropped text");
    let (observer, lines) = recording();

    let stats = index_chunks_observed(&mut conn, &observer).unwrap();

    assert_eq!(stats.chunks_created, 1);
    assert_eq!(
        stable_lines(&lines.borrow()),
        [
            "index: chunking: started (not yet complete)",
            "index: chunking: processed=3/3 unprocessed=0 committed=0",
            "index: chunking: committed"
        ]
    );
    assert_eq!(
        observer.snapshot()["counts"],
        serde_json::json!({
            "chunks_created_committed": 1,
            "sessions_chunk_pending": 3,
            "sessions_chunk_remaining": 0,
            "sessions_chunked_committed": 3,
            "sessions_chunked_empty": 2,
        })
    );
    assert_eq!(
        collect_strings(
            &conn,
            "SELECT json_array(session_id, content, timestamp, src_rowid_lo, src_rowid_hi) FROM qa_chunks ORDER BY id"
        ),
        [r#"["s1","question",1234,1,1]"#]
    );

    seed_session(&conn, "later");
    let next = Observer::default();
    index_chunks_observed(&mut conn, &next).unwrap();
    assert_eq!(
        next.snapshot()["counts"],
        serde_json::json!({
            "chunks_created_committed": 0,
            "sessions_chunk_pending": 1,
            "sessions_chunk_remaining": 0,
            "sessions_chunked_committed": 1,
            "sessions_chunked_empty": 1,
        }),
        "a second pass on the same connection chunks only the new session"
    );
}

#[test]
fn chunk_batches_limit_session_count_and_source_bytes() {
    // why-not: index_chunks, because reaching 8 MiB through it would need megabytes of message text
    let one_byte = ("s".to_owned(), None, 1);
    let four_mib = ("s".to_owned(), None, 4_194_304);
    let over_eight_mib = ("s".to_owned(), None, 8_388_609);
    let no_bytes = ("s".to_owned(), None, 0);

    assert_eq!(
        chunk_batch_len(&vec![one_byte.clone(); 65]),
        64,
        "performance guard (docs/audit/2026-09-20-chunk-index.md): a body batch holds at most 64 sessions"
    );
    assert_eq!(
        chunk_batch_len(&[four_mib.clone(), four_mib, one_byte.clone()]),
        2,
        "exactly 8 MiB fits in one batch"
    );
    assert_eq!(
        chunk_batch_len(&[one_byte, over_eight_mib.clone()]),
        1,
        "an oversized session is not added to a batch"
    );
    assert_eq!(
        chunk_batch_len(&[over_eight_mib, no_bytes.clone()]),
        1,
        "an oversized session is read alone"
    );
    assert_eq!(
        chunk_batch_len(&[no_bytes]),
        1,
        "a session without text still forms a batch"
    );
}

fn query_i64(conn: &Connection, sql: &str) -> i64 {
    conn.query_row(sql, [], |r| r.get(0)).unwrap()
}

fn query_plan(conn: &Connection, sql: &str, params: &[&str]) -> Vec<String> {
    conn.prepare(&format!("EXPLAIN QUERY PLAN {sql}"))
        .unwrap()
        .query_map(rusqlite::params_from_iter(params), |r| r.get(3))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

#[test]
fn chunk_batches_of_65_interleaved_sessions_preserve_order_and_search_ranges() {
    let (_dir, mut conn) = setup_test_db();
    conn.execute_batch(
        "WITH RECURSIVE n(i) AS (SELECT 0 UNION ALL SELECT i + 1 FROM n WHERE i < 64)
         INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime)
         SELECT printf('s%03d', i), 'claude', '/f', '/p', 'slug', 0, 0.0 FROM n;
         WITH RECURSIVE n(i) AS (SELECT 0 UNION ALL SELECT i + 1 FROM n WHERE i < 64),
         turns(turn, role) AS
           (VALUES (0, 'user'), (1, 'system'), (2, 'assistant'), (3, 'assistant'))
         INSERT INTO messages (session_id, role, text)
         SELECT printf('s%03d', i), role, printf('session %d turn %d', i, turn)
         FROM turns, n ORDER BY turn, i DESC;",
    )
    .unwrap();
    let observer = Observer::default();

    let stats = index_chunks_observed(&mut conn, &observer).unwrap();

    assert_eq!(
        observer.snapshot()["counts"],
        serde_json::json!({
            "chunks_created_committed": 65,
            "sessions_chunk_pending": 65,
            "sessions_chunk_remaining": 0,
            "sessions_chunked_committed": 65,
            "sessions_chunked_empty": 0,
        })
    );
    assert_eq!(
        collect_strings(
            &conn,
            "SELECT json_array(session_id, content, src_rowid_lo, src_rowid_hi) FROM qa_chunks WHERE session_id IN ('s000', 's063', 's064') ORDER BY session_id"
        ),
        [
            r#"["s000","session 0 turn 0\nsession 0 turn 2\nsession 0 turn 3",65,260]"#,
            r#"["s063","session 63 turn 0\nsession 63 turn 2\nsession 63 turn 3",2,197]"#,
            r#"["s064","session 64 turn 0\nsession 64 turn 2\nsession 64 turn 3",1,196]"#,
        ],
        "the first and last session of the first batch and the session of the second batch \
         each keep only their own turns, the two answers merged, and their own rowid range"
    );
    assert_eq!(
        query_i64(
            &conn,
            "SELECT COUNT(*) FROM qa_chunks c WHERE c.content IS NOT (
               SELECT group_concat(m.text, char(10) ORDER BY m.rowid) FROM messages m
               WHERE m.session_id = c.session_id AND m.role IN ('user', 'assistant'))"
        ),
        0,
        "every chunk holds its own session's question and answers, newline-joined in rowid order"
    );
    assert_eq!(
        query_i64(
            &conn,
            "SELECT COUNT(*) FROM qa_chunks c WHERE (c.src_rowid_lo, c.src_rowid_hi) IS NOT (
               SELECT min(m.rowid), max(m.rowid) FROM messages m WHERE m.session_id = c.session_id)"
        ),
        0,
        "every chunk's rowid range runs from its own session's first message to its last"
    );
    let sessions = 65;
    let turns_per_session = 4;
    let sessions_per_body_batch = 64;
    assert_eq!(
        (
            stats.message_scans,
            stats.message_batches,
            stats.messages_read
        ),
        (
            1,
            usize::div_ceil(sessions, sessions_per_body_batch),
            sessions * turns_per_session
        ),
        "performance guard (docs/audit/2026-09-20-chunk-index.md): one FTS scan stages every pending message, the sessions cross the 64-session limit into two body batches, and each message is fetched once"
    );
    // why-not: whole plan rows, because index names and the FTS5 index string change with the SQLite version and schema
    conn.execute_batch(CREATE_CHUNK_MESSAGE_ROWS).unwrap();
    let stage = query_plan(&conn, STAGE_CHUNK_MESSAGES, &[]);
    assert_eq!(
        stage.len(),
        2,
        "no plan row but the two below scans messages or sessions: {stage:?}"
    );
    assert!(
        stage[0].starts_with("SCAN m VIRTUAL TABLE "),
        "performance guard (docs/audit/2026-09-20-chunk-index.md): FTS is the single outer scan: {stage:?}"
    );
    assert!(
        stage[1].starts_with("SEARCH s ")
            && stage[1].ends_with("(session_id=?)")
            && !stage[1].contains("AUTOMATIC"),
        "each staged message probes sessions by their key index, not an automatic one: {stage:?}"
    );
    let read = query_plan(&conn, READ_CHUNK_BATCH, &["s000", "s064"]);
    assert_eq!(
        read.len(),
        2,
        "no plan row but the two below scans messages or sessions: {read:?}"
    );
    assert!(
        read[0].starts_with("SEARCH r USING PRIMARY KEY "),
        "a batch reads its sessions' staged rows by key range: {read:?}"
    );
    assert!(
        read[1].starts_with("SCAN m VIRTUAL TABLE ") && read[1].contains('='),
        "each staged row reads its message body by rowid equality, which FTS5 marks with `=` in a virtual table row that always reads SCAN: {read:?}"
    );
}

fn diagnostic(
    path: &Path,
    source: Source,
    lines: LineDiagnostics,
    read_error: bool,
) -> FileParseDiagnostics {
    FileParseDiagnostics {
        file_path: path.to_owned(),
        source,
        lines,
        read_error,
    }
}

#[track_caller]
fn assert_reported_diagnostics(
    returned: &[FileParseDiagnostics],
    conn: &Connection,
    expected: &[FileParseDiagnostics],
) {
    assert_eq!(
        returned, expected,
        "the list the run returns, which the stderr summary counts"
    );
    assert_eq!(
        load_parse_diagnostics(conn).unwrap(),
        expected,
        "the table read after the chunk pass, which --json and the notes report"
    );
}

const NO_LINE_ERRORS: LineDiagnostics = LineDiagnostics {
    invalid_json_lines: 0,
    invalid_utf8_lines: 0,
    incomplete_tail_lines: 0,
};

const ONE_INVALID_JSON_LINE: LineDiagnostics = LineDiagnostics {
    invalid_json_lines: 1,
    ..NO_LINE_ERRORS
};

const ONE_INCOMPLETE_TAIL_LINE: LineDiagnostics = LineDiagnostics {
    incomplete_tail_lines: 1,
    ..NO_LINE_ERRORS
};

#[test]
fn parse_diagnostics_survive_freshness_preservation_and_root_outages_until_repaired() {
    let (db_dir, mut conn) = setup_test_db();
    let tmp = TempDir::new().unwrap();
    let claude_dir = tmp.path().join("claude");
    let codex_dir = tmp.path().join("codex");
    fs::create_dir(&claude_dir).unwrap();
    let path = claude_dir.join("partial.jsonl");
    let valid = "{\"type\":\"user\",\"message\":{\"content\":\"retained question\"}}\n";
    fs::write(&path, format!("{valid}{{broken\n")).unwrap();
    let opts = IndexOptions::incremental(&claude_dir, &codex_dir);
    let partial = [diagnostic(
        &path,
        Source::Claude,
        ONE_INVALID_JSON_LINE,
        false,
    )];
    let stats = scan_and_chunk(&mut conn, &opts, true);
    assert_eq!(stats.indexed, 1);
    assert_reported_diagnostics(&stats.parse_diagnostics, &conn, &partial);
    embed_test_chunks(&mut conn);
    let chunks = collect_strings(
        &conn,
        "SELECT json_array(id, content, generation) FROM qa_chunks",
    );
    let vectors = collect_strings(&conn, "SELECT hex(embedding) FROM vec_chunks");
    drop(conn);
    let mut conn = open_db(&db_dir.path().join("test.db")).unwrap();
    let stats = scan_and_chunk(&mut conn, &opts, true);
    assert_eq!(stats.indexed, 0);
    assert_reported_diagnostics(&stats.parse_diagnostics, &conn, &partial);
    assert_eq!(
        collect_strings(
            &conn,
            "SELECT json_array(id, content, generation) FROM qa_chunks"
        ),
        chunks
    );

    fs::write(&path, valid).unwrap();
    let stats = scan_and_chunk(&mut conn, &opts, false);
    assert_eq!(stats.preserved_embedded, 1);
    assert_reported_diagnostics(&stats.parse_diagnostics, &conn, &partial);
    assert_eq!(
        collect_strings(&conn, "SELECT hex(embedding) FROM vec_chunks"),
        vectors
    );

    let hidden = tmp.path().join("hidden");
    fs::rename(&claude_dir, &hidden).unwrap();
    let stats = scan_and_chunk(&mut conn, &opts, true);
    assert_eq!(
        skipped_roots(&stats),
        [(Source::Claude, SkippedReason::AllRootsMissing, 1)]
    );
    assert_reported_diagnostics(&stats.parse_diagnostics, &conn, &partial);
    fs::rename(&hidden, &claude_dir).unwrap();
    let stats = scan_and_chunk(&mut conn, &opts, true);
    assert_eq!(stats.indexed, 1);
    assert_reported_diagnostics(&stats.parse_diagnostics, &conn, &[]);
    assert_eq!(
        collect_strings(&conn, "SELECT text FROM messages"),
        ["retained question"]
    );

    let tail = claude_dir.join("tail.jsonl");
    fs::write(
        &tail,
        "{\"type\":\"user\",\"message\":{\"content\":\"completed by append",
    )
    .unwrap();
    let stats = scan_and_chunk(&mut conn, &opts, true);
    assert_reported_diagnostics(
        &stats.parse_diagnostics,
        &conn,
        &[diagnostic(
            &tail,
            Source::Claude,
            ONE_INCOMPLETE_TAIL_LINE,
            false,
        )],
    );
    assert_eq!(stats.total_sessions, 1);
    {
        use std::io::Write;
        let mut file = fs::OpenOptions::new().append(true).open(&tail).unwrap();
        file.write_all(b"\"}}\n").unwrap();
    }
    let stats = scan_and_chunk(&mut conn, &opts, true);
    assert_reported_diagnostics(&stats.parse_diagnostics, &conn, &[]);
    assert_eq!(stats.total_sessions, 2);
    assert_eq!(
        collect_strings(&conn, "SELECT text FROM messages ORDER BY rowid"),
        ["retained question", "completed by append"]
    );
    fs::remove_file(tail).unwrap();

    let empty = claude_dir.join("no-messages.jsonl");
    fs::write(&empty, "invalid\n").unwrap();
    let stats = scan_and_chunk(&mut conn, &opts, true);
    assert_reported_diagnostics(
        &stats.parse_diagnostics,
        &conn,
        &[diagnostic(
            &empty,
            Source::Claude,
            ONE_INVALID_JSON_LINE,
            false,
        )],
    );
    assert_eq!(stats.total_sessions, 1);
    fs::remove_file(empty).unwrap();
    let stats = scan_and_chunk(&mut conn, &opts, true);
    assert_reported_diagnostics(&stats.parse_diagnostics, &conn, &[]);
}

#[cfg(unix)]
#[path = "../../tests/support/root_skip.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "src/db/readonly/tests.rs loads the same support file"
)]
#[allow(dead_code, reason = "this file calls only skip_if_root")]
mod root_skip;

#[cfg(unix)]
#[test]
fn read_failure_retains_body_and_line_diagnostics_then_retries_unchanged_metadata() {
    use std::os::unix::fs::PermissionsExt;

    let (_dir, mut conn) = setup_test_db();
    let log = OneLog::new("claude", "s.jsonl");
    fs::write(
        &log.file,
        "{\"type\":\"user\",\"message\":{\"content\":\"kept\"}}\ninvalid\n",
    )
    .unwrap();
    let first = scan_and_chunk(&mut conn, &log.opts(), true);
    assert_reported_diagnostics(
        &first.parse_diagnostics,
        &conn,
        &[diagnostic(
            &log.file,
            Source::Claude,
            ONE_INVALID_JSON_LINE,
            false,
        )],
    );

    let probe = TempDir::new().unwrap();
    fs::set_permissions(probe.path(), fs::Permissions::from_mode(0o555)).unwrap();
    if root_skip::skip_if_root(probe.path()) {
        return;
    }
    let permissions = fs::metadata(&log.file).unwrap().permissions();
    fs::set_permissions(&log.file, fs::Permissions::from_mode(0o000)).unwrap();
    let unreadable = index_from_dirs(&mut conn, &log.rebuild_opts(), true);
    fs::set_permissions(&log.file, permissions).unwrap();
    let unreadable = unreadable.unwrap();
    index_chunks(&mut conn).unwrap();
    assert_eq!((unreadable.indexed, unreadable.total_sessions), (0, 1));
    assert_reported_diagnostics(
        &unreadable.parse_diagnostics,
        &conn,
        &[diagnostic(
            &log.file,
            Source::Claude,
            ONE_INVALID_JSON_LINE,
            true,
        )],
    );
    assert_eq!(
        collect_strings(&conn, "SELECT text FROM messages"),
        ["kept"]
    );

    let retry = scan_and_chunk(&mut conn, &log.opts(), true);
    assert_eq!(
        retry.indexed, 1,
        "a recorded read error makes an unchanged size and mtime read again"
    );
    assert_reported_diagnostics(
        &retry.parse_diagnostics,
        &conn,
        &[diagnostic(
            &log.file,
            Source::Claude,
            ONE_INVALID_JSON_LINE,
            false,
        )],
    );
}

#[cfg(unix)]
#[test]
fn colliding_display_paths_keep_independent_diagnostics_until_each_file_is_resolved() {
    use std::os::unix::ffi::OsStringExt;

    // why-not: no enumeration, because APFS refuses the file names that are not UTF-8 this test needs
    fn index_paths_without_enumeration(
        conn: &mut Connection,
        paths: &[PathBuf],
    ) -> Vec<FileParseDiagnostics> {
        let existing = load_existing_sessions(conn).unwrap();
        let tx = conn.transaction().unwrap();
        let ctx = IndexContext {
            tx: &tx,
            existing: &existing,
            force: false,
            embedded_sessions: EmbeddedSessions::Reembeddable,
        };
        let scan = ScanCoverage::new(
            paths.iter().cloned().map(|p| (p, Source::Claude)).collect(),
            HashMap::from([(Source::Claude, scan::RootScan::ReadExcept(Vec::new()))]),
        );
        index_all(&ctx, &scan.inputs, &Observer::default()).unwrap();
        let returned = cleanup_parse_diagnostics(&tx, &scan).unwrap();
        tx.commit().unwrap();
        index_chunks(conn).unwrap();
        returned
    }

    fn display_paths(diagnostics: &[FileParseDiagnostics]) -> Vec<String> {
        diagnostics
            .iter()
            .map(FileParseDiagnostics::display_path)
            .collect()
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
    let first = index_paths_without_enumeration(&mut conn, &paths);
    assert_reported_diagnostics(
        &first,
        &conn,
        &[
            diagnostic(&paths[2], Source::Claude, ONE_INVALID_JSON_LINE, false),
            diagnostic(&paths[1], Source::Claude, NO_LINE_ERRORS, true),
            diagnostic(&paths[0], Source::Claude, NO_LINE_ERRORS, true),
        ],
    );
    assert_eq!(
        display_paths(&load_parse_diagnostics(&conn).unwrap()),
        [shown, shown, shown],
        "the three files show the same path in --json and the notes"
    );

    drop(conn);
    let mut conn = open_db(&db_dir.path().join("test.db")).unwrap();
    fs::write(
        &paths[2],
        "{\"type\":\"user\",\"message\":{\"content\":\"readable\"}}\n",
    )
    .unwrap();
    let unreadable_only = [
        diagnostic(&paths[1], Source::Claude, NO_LINE_ERRORS, true),
        diagnostic(&paths[0], Source::Claude, NO_LINE_ERRORS, true),
    ];
    let repaired = index_paths_without_enumeration(&mut conn, &paths);
    assert_reported_diagnostics(&repaired, &conn, &unreadable_only);
    let unchanged_rerun = index_paths_without_enumeration(&mut conn, &paths);
    assert_reported_diagnostics(&unchanged_rerun, &conn, &unreadable_only);
    let first_unreadable_gone = index_paths_without_enumeration(&mut conn, &paths[1..]);
    assert_reported_diagnostics(
        &first_unreadable_gone,
        &conn,
        &[diagnostic(&paths[1], Source::Claude, NO_LINE_ERRORS, true)],
    );
    let both_unreadable_gone = index_paths_without_enumeration(&mut conn, &paths[2..]);
    assert_reported_diagnostics(&both_unreadable_gone, &conn, &[]);
    assert_eq!(
        collect_strings(&conn, "SELECT text FROM messages"),
        ["readable"]
    );
}

#[test]
fn failed_fts_transaction_never_reports_saved_files() {
    let (_dir, mut conn) = setup_test_db();
    let source = TempDir::new().unwrap();
    fs::write(
        source.path().join("s.jsonl"),
        r#"{"type":"user","message":{"role":"user","content":"question"}}"#,
    )
    .unwrap();
    conn.execute_batch("CREATE TRIGGER fail_session BEFORE INSERT ON sessions BEGIN SELECT RAISE(ABORT, 'injected FTS failure'); END;").unwrap();
    let (observer, lines) = recording();
    let absent = source.path().join("absent");
    let opts = IndexOptions::incremental(source.path(), &absent);
    let error = index_from_dirs_observed(&mut conn, &opts, true, &observer)
        .err()
        .unwrap();
    assert_eq!(
        error
            .downcast_ref::<rusqlite::Error>()
            .map(ToString::to_string)
            .as_deref(),
        Some("injected FTS failure"),
        "the SQLite error that aborted the save, under any context the run adds"
    );
    assert_eq!(
        observer.snapshot()["counts"],
        serde_json::json!({
            "files_discovered": 1,
            "files_remaining": 1,
            "files_updated_committed": 0,
        }),
        "the file whose save failed stays remaining and none counts as committed"
    );
    assert!(collect_strings(&conn, "SELECT session_id FROM sessions").is_empty());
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
    conn.execute_batch("DROP TRIGGER fail_session;").unwrap();
    assert_eq!(index_from_dirs(&mut conn, &opts, true).unwrap().indexed, 1);
}

#[test]
fn a_codex_log_whose_name_gives_no_session_id_counts_as_empty_without_being_opened() {
    let (_dir, mut conn) = setup_test_db();
    let log = OneLog::new("codex", ".jsonl.zst");
    fs::write(&log.file, "not a zstd stream").unwrap();

    let counts = counts_of_an_index_and_chunk_pass(&mut conn, &log.opts(), true);

    assert_eq!(
        (counts, load_parse_diagnostics(&conn).unwrap().len()),
        (
            scan_counts(&[("files_discovered", 1), ("files_empty", 1)]),
            0
        )
    );
}

#[test]
fn file_outcome_counts_partition_empty_failed_and_deferred_work() {
    let (_dir, mut conn) = setup_test_db();
    let log = OneLog::new("claude", "good.jsonl");
    let opts = log.opts();
    let body = r#"{"type":"user","message":{"role":"user","content":"question"}}"#;
    assert_eq!(
        counts_of_an_index_and_chunk_pass(&mut conn, &opts, true),
        scan_counts(&[]),
        "a root with no logs reports every file outcome as zero"
    );

    fs::write(&log.file, body).unwrap();
    fs::write(log.claude.join("empty.jsonl"), "\n").unwrap();
    fs::write(log.claude.join("broken.jsonl"), "{broken}\n").unwrap();
    assert_eq!(
        counts_of_an_index_and_chunk_pass(&mut conn, &opts, true),
        scan_counts(&[
            ("files_discovered", 3),
            ("files_updated", 1),
            ("files_empty", 1),
            ("files_failed", 1),
            ("files_updated_committed", 1),
            ("sessions_chunked_committed", 1),
            ("chunks_created_committed", 1),
            ("sessions_chunk_pending", 1)
        ])
    );
    assert_eq!(
        counts_of_an_index_and_chunk_pass(&mut conn, &opts, true),
        scan_counts(&[
            ("files_discovered", 3),
            ("files_unchanged", 1),
            ("files_empty", 1),
            ("files_failed", 1)
        ]),
        "the empty and broken logs are read again because no session holds them"
    );

    embed_test_chunks(&mut conn);
    fs::write(&log.file, format!("{body}\n{body}\n")).unwrap();
    assert_eq!(
        counts_of_an_index_and_chunk_pass(&mut conn, &opts, false),
        scan_counts(&[
            ("files_discovered", 3),
            ("files_empty", 1),
            ("files_failed", 1),
            ("files_deferred", 1)
        ]),
        "a run without the model defers the changed log of an embedded session"
    );
}

#[test]
fn a_model_absent_run_reconciles_an_unembedded_log_that_grew_and_defers_the_embedded_one() {
    let (_dir, mut conn) = setup_test_db();
    let log = OneLog::new("claude", "embedded.jsonl");
    let opts = log.opts();
    write_reuse_conversation(&log.file, &[("user", "embedded question")]);
    scan_and_chunk(&mut conn, &opts, true);
    embed_test_chunks(&mut conn);
    let embedded = vector_rows_with_ids_and_generations(&conn);
    write_reuse_conversation(
        &log.file,
        &[
            ("user", "embedded question"),
            ("user", "embedded follow-up"),
        ],
    );
    let unembedded = log.claude.join("unembedded.jsonl");
    write_reuse_conversation(&unembedded, &[("user", "pending question")]);
    scan_and_chunk(&mut conn, &opts, false);
    assert_eq!(
        chunk_ranges(&conn),
        [
            r#"["embedded question",1,1]"#,
            r#"["pending question",2,2]"#
        ]
    );
    let pending_chunk_identity =
        "SELECT json_array(id, generation) FROM qa_chunks WHERE content = 'pending question'";
    let identity_before = collect_strings(&conn, pending_chunk_identity);

    write_reuse_conversation(
        &unembedded,
        &[("user", "pending question"), ("user", "appended question")],
    );
    assert_eq!(
        counts_of_an_index_and_chunk_pass(&mut conn, &opts, false),
        scan_counts(&[
            ("files_discovered", 2),
            ("files_updated", 1),
            ("files_deferred", 1),
            ("files_updated_committed", 1),
            ("chunks_matched_committed", 1),
            ("chunks_reconciled_created_committed", 1)
        ]),
        "the index already reconciled the chunks of the grown log, so the chunk pass creates none"
    );
    assert_eq!(
        collect_strings(&conn, pending_chunk_identity),
        identity_before,
        "the matched chunk keeps its id and generation"
    );
    assert_eq!(
        chunk_ranges(&conn),
        [
            r#"["embedded question",1,1]"#,
            r#"["pending question",2,2]"#,
            r#"["appended question",3,3]"#,
        ]
    );
    assert_eq!(
        collect_strings(
            &conn,
            "SELECT text FROM messages WHERE session_id = 'unembedded' ORDER BY rowid"
        ),
        ["pending question", "appended question"]
    );
    assert_eq!(
        vector_rows_with_ids_and_generations(&conn),
        embedded,
        "the deferred session keeps its chunk and vector rows"
    );
}

fn reuse_conversation(messages: &[(&str, &str)]) -> String {
    messages
        .iter()
        .map(|(role, text)| {
            serde_json::json!({"type": role, "message": {"role": role, "content": text}})
                .to_string()
                + "\n"
        })
        .collect()
}

fn write_reuse_conversation(path: &Path, messages: &[(&str, &str)]) {
    fs::write(path, reuse_conversation(messages)).unwrap();
}

fn chunk_vectors_without_ids(conn: &Connection) -> Vec<String> {
    collect_strings(
        conn,
        "SELECT json_array(c.content, v.sub_idx, hex(v.embedding)) FROM qa_chunks c JOIN vec_chunks v ON c.id = v.chunk_id ORDER BY c.content, v.sub_idx, hex(v.embedding)",
    )
}

fn vector_rows_with_ids_and_generations(conn: &Connection) -> Vec<String> {
    collect_strings(
        conn,
        "SELECT json_array(c.id, c.generation, c.content, v.rowid, hex(v.embedding)) FROM qa_chunks c JOIN vec_chunks v ON c.id = v.chunk_id ORDER BY c.id",
    )
}

fn embedded_contents(conn: &Connection) -> Vec<String> {
    collect_strings(
        conn,
        "SELECT c.content FROM qa_chunks c JOIN vec_chunks v ON c.id = v.chunk_id ORDER BY c.id",
    )
}

fn assert_a_session_indexed_after_enumeration_survives_orphan_cleanup(embed_capable: bool) {
    use rusqlite::{Error as SqliteError, ErrorCode};
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    let (db_dir, mut conn) = setup_test_db();
    let log = Rc::new(OneLog::new("claude", "new.jsonl"));
    let writer = open_db(&db_dir.path().join("test.db")).unwrap();
    let writer_does_not_wait_for_the_lock = Duration::ZERO;
    writer
        .busy_timeout(writer_does_not_wait_for_the_lock)
        .unwrap();
    let writer = RefCell::new(writer);
    let writer_log = Rc::clone(&log);
    let saved = Rc::new(RefCell::new(None));
    let writer_saved = Rc::clone(&saved);
    let index_new = Rc::new(move || -> Result<()> {
        let mut writer = writer.borrow_mut();
        index_from_dirs(&mut writer, &writer_log.opts(), true)?;
        index_chunks(&mut writer)?;
        assert_eq!(
            embed_pending(&mut writer, &MockEmbedder::new())?.embedded,
            1
        );
        *writer_saved.borrow_mut() = Some(chunk_vectors_without_ids(&writer));
        Ok(())
    });
    let attempted = Rc::new(Cell::new(false));
    let observer_attempted = Rc::clone(&attempted);
    let observer_index = Rc::clone(&index_new);
    let path = log.file.clone();
    let observer = Observer::with_reporter(move |line| {
        if line.starts_with("index: enumeration: complete") {
            assert!(!observer_attempted.replace(true));
            write_reuse_conversation(
                &path,
                &[("user", "new question"), ("assistant", "new answer")],
            );
            // why-not: unwrap_err, because if the run let the writer in, the outcome asserts must report it
            if let Err(error) = observer_index() {
                assert_eq!(
                    error
                        .downcast_ref::<SqliteError>()
                        .and_then(SqliteError::sqlite_error_code),
                    Some(ErrorCode::DatabaseBusy),
                    "only writer contention permits a retry: {error:#}"
                );
            }
        }
    });

    index_from_dirs_observed(&mut conn, &log.opts(), embed_capable, &observer).unwrap();
    assert!(
        attempted.get(),
        "the writer ran once on this thread, which fixes one order; a second `recall index` would wait for the lock instead"
    );
    // why-not: unconditional, because indexing again would restore a session the run's cleanup deleted
    if saved.borrow().is_none() {
        index_new().unwrap();
    }
    assert_eq!(
        collect_strings(&conn, "SELECT session_id FROM sessions"),
        ["new"]
    );
    assert_eq!(
        collect_strings(&conn, "SELECT text FROM messages ORDER BY rowid"),
        ["new question", "new answer"]
    );
    assert_eq!(embedded_contents(&conn), ["new question\nnew answer"]);
    assert_eq!(
        chunk_vectors_without_ids(&conn),
        *saved.borrow().as_ref().unwrap()
    );
}

#[test]
fn a_session_indexed_after_enumeration_survives_orphan_cleanup() {
    assert_a_session_indexed_after_enumeration_survives_orphan_cleanup(true);
}

#[test]
fn a_session_indexed_after_enumeration_survives_orphan_cleanup_by_a_model_absent_run() {
    assert_a_session_indexed_after_enumeration_survives_orphan_cleanup(false);
}

fn chunk_ranges(conn: &Connection) -> Vec<String> {
    collect_strings(
        conn,
        "SELECT json_array(content, src_rowid_lo, src_rowid_hi) FROM qa_chunks ORDER BY src_rowid_lo",
    )
}

const ROLLOUT_NAME: &str = "rollout-2026-04-27T00-00-00-01900000-0000-7000-8000-000000000001.jsonl";
const ROLLOUT_TURNS: &str = concat!(
    r#"{"timestamp":"2026-04-27T00:00:01Z","type":"response_item","payload":{"role":"user","content":[{"type":"input_text","text":"which flag disables the cache"}]}}"#,
    "\n",
    r#"{"timestamp":"2026-04-27T00:00:02Z","type":"response_item","payload":{"role":"assistant","content":[{"type":"output_text","text":"pass --no-cache"}]}}"#,
    "\n",
);

fn compress_log(plain: &Path) -> PathBuf {
    let compressed = plain.with_file_name(format!(
        "{}.zst",
        plain.file_name().unwrap().to_str().unwrap()
    ));
    let body = fs::read(plain).unwrap();
    fs::write(&compressed, zstd::encode_all(body.as_slice(), 0).unwrap()).unwrap();
    compressed
}

fn session_row(conn: &Connection) -> Vec<String> {
    collect_strings(
        conn,
        "SELECT json_array(session_id, file_path, slug, project, timestamp) FROM sessions",
    )
}

const ROLLOUT_META: &str = r#"{"timestamp":"2026-04-27T00:00:00Z","type":"session_meta","payload":{"id":"01900000-0000-7000-8000-000000000001","cwd":"/proj"}}"#;

fn session_identity_without_its_path(conn: &Connection) -> Vec<String> {
    collect_strings(
        conn,
        "SELECT json_array(session_id, slug, project, timestamp) FROM sessions",
    )
}

fn assert_rollout_relocated(body: &str, archive: bool) {
    let (_db, mut conn) = setup_test_db();
    let roots = CodexRoots::new();
    let opts = IndexOptions {
        codex_archived_dir: archive.then_some(roots.archived.as_path()),
        ..roots.opts()
    };
    let live = roots.day.join(ROLLOUT_NAME);
    fs::write(&live, body).unwrap();
    scan_and_chunk(&mut conn, &opts, true);
    assert_eq!(embed_test_chunks(&mut conn), 1);
    let identity = session_identity_without_its_path(&conn);
    let vectors = chunk_vectors_without_ids(&conn);

    let mut moved = compress_log(&live);
    if archive {
        let archived = roots.archived.join(moved.file_name().unwrap());
        fs::rename(&moved, &archived).unwrap();
        moved = archived;
    }
    fs::remove_file(live).unwrap();
    let stats = index_from_dirs(&mut conn, &opts, true).unwrap();

    assert_eq!(stats.total_sessions, 1);
    assert!(stats.skipped_roots.is_empty());
    assert_eq!(
        collect_strings(&conn, "SELECT file_path FROM sessions"),
        [moved.to_str().unwrap()]
    );
    assert_eq!(session_identity_without_its_path(&conn), identity);
    assert_eq!(chunk_vectors_without_ids(&conn), vectors);
    index_chunks(&mut conn).unwrap();
    assert_reported_diagnostics(&stats.parse_diagnostics, &conn, &[]);
}

#[test]
fn relocating_a_rollout_keeps_its_identity_and_vectors_with_or_without_metadata() {
    for archive in [false, true] {
        for body in [
            &format!("{ROLLOUT_META}\n{ROLLOUT_TURNS}")[..],
            ROLLOUT_TURNS,
        ] {
            assert_rollout_relocated(body, archive);
        }
    }
}

#[test]
fn plain_codex_log_is_indexed_once_when_its_compressed_copy_sits_beside_it() {
    let (_db, mut conn) = setup_test_db();
    let roots = CodexRoots::new();
    let plain = roots.day.join(ROLLOUT_NAME);
    fs::write(&plain, ROLLOUT_TURNS).unwrap();
    compress_log(&plain);
    let opts = roots.opts();

    let first = scan_and_chunk(&mut conn, &opts, true);
    let second = index_from_dirs(&mut conn, &opts, true).unwrap();

    assert_eq!((first.indexed, first.total_sessions), (1, 1));
    assert_eq!(
        second.indexed, 0,
        "while Codex compresses a log, the plain file and its .zst copy coexist; indexing both would make each run replace the session row with the other path"
    );
    assert_eq!(
        collect_strings(&conn, "SELECT file_path FROM sessions"),
        [plain.to_str().unwrap()]
    );
}

#[test]
fn compressed_codex_log_keeps_its_session_while_an_empty_plain_copy_sits_beside_it() {
    let (_db, mut conn) = setup_test_db();
    let roots = CodexRoots::new();
    let plain = roots.day.join(ROLLOUT_NAME);
    fs::write(&plain, ROLLOUT_TURNS).unwrap();
    compress_log(&plain);
    fs::remove_file(&plain).unwrap();
    let opts = roots.opts();
    scan_and_chunk(&mut conn, &opts, true);
    embed_test_chunks(&mut conn);
    conn.execute("UPDATE sessions SET files_scanned = NULL", [])
        .unwrap();
    let row_before = session_row(&conn);
    let vectors_before = chunk_vectors_without_ids(&conn);
    assert!(!vectors_before.is_empty());

    fs::write(&plain, "").unwrap();
    let scanned = index_from_dirs(&mut conn, &opts, true).unwrap();
    settle(&mut conn, &scanned, &Observer::default()).unwrap();
    let pending = "SELECT COUNT(*) FROM sessions WHERE files_scanned IS NULL";
    assert_eq!(query_i64(&conn, pending), 1);
    assert_eq!(session_row(&conn), row_before);
    assert_eq!(chunk_vectors_without_ids(&conn), vectors_before);

    fs::remove_file(plain).unwrap();
    let scanned = index_from_dirs(&mut conn, &opts, true).unwrap();
    settle(&mut conn, &scanned, &Observer::default()).unwrap();
    assert_eq!(query_i64(&conn, pending), 0);
    assert_eq!(chunk_vectors_without_ids(&conn), vectors_before);
}

#[test]
fn compressed_logs_are_indexed_only_from_codex_roots() {
    let (_db, mut conn) = setup_test_db();
    let tmp = TempDir::new().unwrap();
    let claude_dir = tmp.path().join("claude_projects");
    let codex_dir = tmp.path().join("codex_sessions");
    fs::create_dir_all(&claude_dir).unwrap();
    fs::create_dir_all(&codex_dir).unwrap();
    fs::write(
        claude_dir.join("a.jsonl.zst"),
        zstd::encode_all(FRESHNESS_QUESTION.as_bytes(), 0).unwrap(),
    )
    .unwrap();
    fs::write(
        claude_dir.join("b.zst"),
        zstd::encode_all(FRESHNESS_QUESTION.as_bytes(), 0).unwrap(),
    )
    .unwrap();
    fs::write(claude_dir.join("c.jsonl.gz"), FRESHNESS_QUESTION).unwrap();
    let codex_log = codex_dir
        .join("rollout-2026-04-27T00-00-00-01900000-0000-7000-8000-000000000002.jsonl.zst");
    fs::write(
        &codex_log,
        zstd::encode_all(rollout_body(2, "compressed").as_bytes(), 0).unwrap(),
    )
    .unwrap();
    fs::write(
        codex_dir.join("b.zst"),
        zstd::encode_all(rollout_body(3, "bare zst").as_bytes(), 0).unwrap(),
    )
    .unwrap();
    fs::write(codex_dir.join("c.jsonl.gz"), rollout_body(4, "gz")).unwrap();

    let stats = index_from_dirs(
        &mut conn,
        &IndexOptions::incremental(&claude_dir, &codex_dir),
        true,
    )
    .unwrap();

    assert_eq!(
        collect_strings(&conn, "SELECT session_id FROM sessions"),
        ["01900000-0000-7000-8000-000000000002"]
    );
    assert_eq!(
        collect_strings(&conn, "SELECT file_path FROM sessions"),
        [codex_log.to_str().unwrap()]
    );
    index_chunks(&mut conn).unwrap();
    assert_reported_diagnostics(&stats.parse_diagnostics, &conn, &[]);
}

#[test]
fn undecodable_compressed_codex_log_is_reported_as_a_read_error_and_other_sessions_index() {
    let (_db, mut conn) = setup_test_db();
    let tmp = TempDir::new().unwrap();
    let claude_dir = tmp.path().join("claude_projects");
    let codex_dir = tmp.path().join("codex_sessions");
    let day_dir = codex_dir.join("2026/04/27");
    fs::create_dir_all(&day_dir).unwrap();
    fs::write(day_dir.join(ROLLOUT_NAME), ROLLOUT_TURNS).unwrap();
    let corrupt =
        day_dir.join("rollout-2026-04-27T00-00-00-01900000-0000-7000-8000-000000000002.jsonl.zst");
    let mut truncated = zstd::encode_all(ROLLOUT_TURNS.as_bytes(), 0).unwrap();
    truncated.truncate(truncated.len() / 2);
    fs::write(&corrupt, truncated).unwrap();

    let stats = index_from_dirs(
        &mut conn,
        &IndexOptions::incremental(&claude_dir, &codex_dir),
        true,
    )
    .unwrap();

    assert_eq!((stats.indexed, stats.total_sessions), (1, 1));
    index_chunks(&mut conn).unwrap();
    assert_reported_diagnostics(
        &stats.parse_diagnostics,
        &conn,
        &[diagnostic(&corrupt, Source::Codex, NO_LINE_ERRORS, true)],
    );
}

fn rollout_name(n: u8) -> String {
    format!("rollout-2026-04-27T00-00-00-01900000-0000-7000-8000-0000000000{n:02}.jsonl")
}

fn rollout_body(n: u8, topic: &str) -> String {
    format!(
        r#"{{"timestamp":"2026-04-27T00:00:00Z","type":"session_meta","payload":{{"id":"01900000-0000-7000-8000-0000000000{n:02}","cwd":"/proj"}}}}
{{"timestamp":"2026-04-27T00:00:01Z","type":"response_item","payload":{{"role":"user","content":[{{"type":"input_text","text":"{topic} question"}}]}}}}
"#
    )
}

struct CodexRoots {
    tmp: TempDir,
    claude: PathBuf,
    sessions: PathBuf,
    day: PathBuf,
    archived: PathBuf,
}

impl CodexRoots {
    fn new() -> Self {
        let tmp = TempDir::new().unwrap();
        let claude = tmp.path().join("claude_projects");
        let sessions = tmp.path().join(".codex/sessions");
        let day = sessions.join("2026/04/27");
        let archived = tmp.path().join(".codex/archived_sessions");
        fs::create_dir_all(&day).unwrap();
        fs::create_dir_all(&archived).unwrap();
        Self {
            tmp,
            claude,
            sessions,
            day,
            archived,
        }
    }

    fn opts(&self) -> IndexOptions<'_> {
        IndexOptions {
            force: false,
            claude_dir: &self.claude,
            codex_dir: &self.sessions,
            codex_archived_dir: Some(&self.archived),
        }
    }
}

fn session_ids(conn: &Connection) -> Vec<String> {
    collect_strings(conn, "SELECT session_id FROM sessions ORDER BY session_id")
}

#[test]
fn missing_archived_root_keeps_its_sessions_and_still_removes_sessions_deleted_elsewhere() {
    let (_db, mut conn) = setup_test_db();
    let roots = CodexRoots::new();
    fs::write(roots.day.join(rollout_name(1)), rollout_body(1, "live")).unwrap();
    fs::write(
        roots.archived.join(rollout_name(2)),
        rollout_body(2, "archived"),
    )
    .unwrap();
    let deleted = roots.day.join(rollout_name(3));
    fs::write(&deleted, rollout_body(3, "deleted")).unwrap();
    assert_eq!(
        index_from_dirs(&mut conn, &roots.opts(), true)
            .unwrap()
            .total_sessions,
        3
    );

    fs::remove_dir_all(&roots.archived).unwrap();
    fs::remove_file(&deleted).unwrap();
    // An unreadable part of the live root takes precedence over the missing archive.
    let incomplete = roots.sessions.join("deep");
    fs::create_dir_all(incomplete.join("a/b/c/d/e/f/g/h/i")).unwrap();
    let partial = index_from_dirs(&mut conn, &roots.opts(), true).unwrap();
    assert_eq!(partial.total_sessions, 3);
    assert_eq!(
        skipped_roots(&partial),
        [(Source::Codex, SkippedReason::IncompleteEnumeration, 2)]
    );
    fs::remove_dir_all(incomplete).unwrap();

    let stats = index_from_dirs(&mut conn, &roots.opts(), true).unwrap();

    assert_eq!(
        session_ids(&conn),
        [
            "01900000-0000-7000-8000-000000000001",
            "01900000-0000-7000-8000-000000000002"
        ]
    );
    assert_eq!(
        skipped_roots(&stats),
        [(Source::Codex, SkippedReason::SomeRootsMissing, 1)]
    );
    assert_eq!(stats.skipped_roots[0].reason.as_str(), "missing_root");
    assert_eq!(
        stats.skipped_roots[0].note(),
        "a codex root is unavailable — preserved 1 existing session(s) under it and reconciled the rest; re-run `recall index` once the root is back so a full scan can reconcile them",
        "the other Codex root was cleaned, so the note must not claim nothing was deleted"
    );

    fs::create_dir(&roots.archived).unwrap();
    let reconciled = index_from_dirs(&mut conn, &roots.opts(), true).unwrap();
    assert!(reconciled.skipped_roots.is_empty());
    fs::remove_dir(&roots.archived).unwrap();
    fs::remove_file(roots.day.join(rollout_name(1))).unwrap();
    let empty = index_from_dirs(&mut conn, &roots.opts(), true).unwrap();
    assert!(empty.skipped_roots.is_empty());
    assert!(session_ids(&conn).is_empty());
}

#[cfg(unix)]
#[test]
fn missing_archived_root_keeps_its_parse_diagnostics_and_still_clears_those_deleted_elsewhere() {
    let (_db, mut conn) = setup_test_db();
    let roots = CodexRoots::new();
    let mut undecodable = zstd::encode_all(rollout_body(2, "broken").as_bytes(), 0).unwrap();
    undecodable.truncate(undecodable.len() / 2);
    let archived = roots.archived.join(format!("{}.zst", rollout_name(2)));
    let deleted = roots.day.join(format!("{}.zst", rollout_name(3)));
    fs::write(&archived, &undecodable).unwrap();
    fs::write(&deleted, &undecodable).unwrap();
    let first = scan_and_chunk(&mut conn, &roots.opts(), true);
    assert_reported_diagnostics(
        &first.parse_diagnostics,
        &conn,
        &[
            diagnostic(&archived, Source::Codex, NO_LINE_ERRORS, true),
            diagnostic(&deleted, Source::Codex, NO_LINE_ERRORS, true),
        ],
    );

    fs::remove_dir_all(&roots.archived).unwrap();
    fs::remove_file(&deleted).unwrap();
    let second = scan_and_chunk(&mut conn, &roots.opts(), true);
    assert_reported_diagnostics(
        &second.parse_diagnostics,
        &conn,
        &[diagnostic(&archived, Source::Codex, NO_LINE_ERRORS, true)],
    );
}

#[test]
fn an_unreadable_archive_or_parent_preserves_logs_moved_out_of_the_live_root() {
    use std::os::unix::fs::PermissionsExt;
    for lock_parent in [false, true] {
        let (_db, mut conn) = setup_test_db();
        let roots = CodexRoots::new();
        let parent = roots.tmp.path().join("separate");
        let archive = parent.join("archive");
        fs::create_dir_all(&archive).unwrap();
        let opts = IndexOptions {
            codex_archived_dir: Some(&archive),
            ..roots.opts()
        };
        let moved = roots.day.join(rollout_name(3));
        fs::write(roots.day.join(rollout_name(1)), rollout_body(1, "live")).unwrap();
        fs::write(archive.join(rollout_name(2)), rollout_body(2, "archived")).unwrap();
        fs::write(&moved, rollout_body(3, "moved")).unwrap();
        index_from_dirs(&mut conn, &opts, true).unwrap();
        let before = session_ids(&conn);
        assert_eq!(before.len(), 3);
        fs::rename(moved, archive.join(rollout_name(3))).unwrap();
        let locked = if lock_parent { &parent } else { &archive };
        let permissions = fs::metadata(locked).unwrap().permissions();
        fs::set_permissions(locked, fs::Permissions::from_mode(0o000)).unwrap();
        let stats = index_from_dirs(&mut conn, &opts, true);
        fs::set_permissions(locked, permissions).unwrap();
        assert_eq!(
            skipped_roots(&stats.unwrap()),
            [(Source::Codex, SkippedReason::IncompleteEnumeration, 2)]
        );
        assert_eq!(session_ids(&conn), before);
    }
}

const SESSION_LOGS: &str =
    "SELECT json_array(session_id, file_path) FROM sessions ORDER BY session_id";

fn session_log(session_id: u8, log: &Path) -> String {
    session_message(session_id, log.to_str().unwrap())
}

fn session_message(session_id: u8, text: &str) -> String {
    serde_json::json!([
        format!("01900000-0000-7000-8000-0000000000{session_id:02}"),
        text
    ])
    .to_string()
}

#[test]
fn a_log_rewritten_under_a_new_session_id_keeps_the_session_another_log_took_over_in_the_same_run()
{
    let (_db, mut conn) = setup_test_db();
    let roots = CodexRoots::new();
    let renamed = roots.archived.join("rollout-a.jsonl");
    fs::write(&renamed, rollout_body(1, "first")).unwrap();
    index_from_dirs(&mut conn, &roots.opts(), true).unwrap();

    fs::write(&renamed, rollout_body(2, "renamed")).unwrap();
    let heir = roots.day.join("rollout-b.jsonl");
    fs::write(&heir, rollout_body(1, "inherited")).unwrap();
    index_from_dirs(&mut conn, &roots.opts(), true).unwrap();

    assert_eq!(
        collect_strings(&conn, SESSION_LOGS),
        [session_log(1, &heir), session_log(2, &renamed)]
    );
    assert_eq!(
        collect_strings(&conn, MESSAGES_BY_SESSION),
        [
            session_message(1, "inherited question"),
            session_message(2, "renamed question")
        ]
    );
}

#[test]
fn a_log_reduced_to_metadata_counts_as_empty_and_keeps_the_session_another_log_took_over_in_the_same_run()
 {
    let (_db, mut conn) = setup_test_db();
    let roots = CodexRoots::new();
    let emptied = roots.archived.join("rollout-a.jsonl");
    fs::write(&emptied, rollout_body(1, "first")).unwrap();
    index_from_dirs(&mut conn, &roots.opts(), true).unwrap();

    fs::write(&emptied, ROLLOUT_META).unwrap();
    let heir = roots.day.join("rollout-b.jsonl");
    fs::write(&heir, rollout_body(1, "inherited")).unwrap();
    let observer = Observer::default();
    let stats = index_from_dirs_observed(&mut conn, &roots.opts(), true, &observer).unwrap();

    assert_eq!(
        (
            stats.indexed,
            observer.snapshot()["counts"]["files_empty"].clone()
        ),
        (1, serde_json::json!(1))
    );
    assert_eq!(
        collect_strings(&conn, SESSION_LOGS),
        [session_log(1, &heir)]
    );
    assert_eq!(
        collect_strings(&conn, MESSAGES_BY_SESSION),
        [session_message(1, "inherited question")]
    );
}

const SESSION_VECTORS: &str = "SELECT json_array(c.session_id, c.id, c.vec_rowid_lo, c.vec_rowid_hi, v.rowid, v.sub_idx) \
     FROM vec_chunks v LEFT JOIN qa_chunks c ON c.id = v.chunk_id ORDER BY v.rowid";

fn session_vectors(conn: &Connection, session_id: &str) -> Vec<String> {
    collect_strings(conn, SESSION_VECTORS)
        .into_iter()
        .filter(|row| row.starts_with(&format!("[\"{session_id}\",")))
        .collect()
}

fn two_logs_with_two_vectors_per_chunk(conn: &mut Connection) -> OneLog {
    let log = OneLog::new("claude", "a.jsonl");
    write_reuse_conversation(
        &log.file,
        &[("user", "a question"), ("assistant", "a answer")],
    );
    write_reuse_conversation(
        &log.claude.join("b.jsonl"),
        &[
            ("user", "b question"),
            ("assistant", "b answer"),
            ("user", "b follow-up"),
            ("assistant", "b second answer"),
        ],
    );
    assert_eq!(index_from_dirs(conn, &log.opts(), true).unwrap().indexed, 2);
    index_chunks(conn).unwrap();
    assert_eq!(
        embed_pending(conn, &MockEmbedder::with_vectors_per_text(2))
            .unwrap()
            .embedded,
        3
    );
    log
}

fn assert_vector_cleanup(replace_log: bool, foreign_range: bool) {
    let (_dir, mut conn) = setup_test_db();
    let log = two_logs_with_two_vectors_per_chunk(&mut conn);
    let other = session_vectors(&conn, "b");
    assert_eq!(other.len(), 4);
    assert_eq!(session_vectors(&conn, "a").len(), 2);
    if foreign_range {
        conn.execute_batch(
            "UPDATE qa_chunks SET (vec_rowid_lo, vec_rowid_hi) =
             (SELECT min(vec_rowid_lo), max(vec_rowid_hi) FROM qa_chunks WHERE session_id = 'b')
             WHERE session_id = 'a'",
        )
        .unwrap();
    }
    if replace_log {
        write_reuse_conversation(&log.file, &[("user", "replacement")]);
    } else {
        fs::remove_file(&log.file).unwrap();
    }
    let counts = counts_of_an_index_and_chunk_pass(&mut conn, &log.opts(), true);
    assert_eq!(counts["chunks_removed_committed"], usize::from(replace_log));
    let remaining = collect_strings(
        &conn,
        "SELECT content FROM qa_chunks WHERE session_id = 'a'",
    );
    assert_eq!(
        remaining,
        if replace_log {
            &["replacement"][..]
        } else {
            &[]
        }
    );
    assert_eq!(session_vectors(&conn, "b"), other);
    assert_eq!(
        query_i64(&conn, "SELECT count(*) FROM vec_chunks"),
        if foreign_range { 6 } else { 4 }
    );
}

#[test]
fn deleting_a_session_removes_every_vector_of_its_chunks_and_keeps_the_other_sessions_vectors() {
    assert_vector_cleanup(false, false);
}

#[test]
fn deleting_a_session_whose_chunk_records_another_chunks_vector_range_keeps_that_vector() {
    assert_vector_cleanup(false, true);
}
