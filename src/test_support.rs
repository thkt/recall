#[path = "../tests/support/claude.rs"]
pub(crate) mod claude;
#[path = "../tests/support/index_counts.rs"]
pub(crate) mod counts;
#[path = "../tests/support/files.rs"]
pub(crate) mod files;
#[path = "../tests/support/permissions.rs"]
pub(crate) mod permissions;

use std::borrow::Borrow;
use std::fs::{self, File};
use std::io::{self, Write};
use std::panic::catch_unwind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};
use std::{env, process::Command, thread};

use rusqlite::{
    Connection, Params, Row,
    types::{FromSql, Value as SqlValue},
};
use tracing::subscriber::with_default;

use crate::commands::open_or_create_db;
use crate::commands::search::SearchArgs;
use crate::embedding::{ChunkedEmbedding, Embed, EmbedError};
use crate::envelope::CommandOutput;
use crate::indexer::{FileParseDiagnostics, IndexOptions};
use crate::model::EmbedderLoad;
use crate::output::write_success;
use crate::parser::{LineDiagnostics, ParseResult, Role, Source, parse_log};
use crate::{db, embedder};

#[track_caller]
pub(crate) fn wait_for<T>(seconds: u64, mut poll: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    loop {
        if let Some(value) = poll() {
            return value;
        }
        assert!(Instant::now() < deadline, "timed out after {seconds}s");
        thread::sleep(Duration::from_millis(10));
    }
}

pub(crate) fn test_process(test: &str) -> Command {
    let mut command = Command::new(env::current_exe().unwrap());
    command.args(["--exact", test, "--nocapture"]);
    command
}

pub(crate) fn turns(parsed: &ParseResult) -> Vec<(Role, &str)> {
    parsed
        .messages
        .iter()
        .map(|m| (m.role, m.text.as_str()))
        .collect()
}

pub(crate) fn parse_checked_session(path: &Path, source: Source) -> ParseResult {
    let parsed = parse_log(path, source, None).unwrap().unwrap();
    let classification = parse_log(path, source, Some(File::open(path).unwrap()))
        .unwrap()
        .unwrap();
    assert_eq!(
        classification.metadata.session_id,
        parsed.metadata.session_id
    );
    assert!(classification.messages.is_empty() && classification.scanned_files.is_empty());
    assert_eq!(classification.origin, parsed.origin);
    assert_eq!(classification.diagnostics, parsed.diagnostics);
    parsed
}

impl From<[i64; 3]> for LineDiagnostics {
    fn from([json, utf8, tail]: [i64; 3]) -> Self {
        Self {
            invalid_json_lines: json,
            invalid_utf8_lines: utf8,
            incomplete_tail_lines: tail,
        }
    }
}

pub(crate) fn diagnostic(
    path: impl Into<PathBuf>,
    source: Source,
    lines: [i64; 3],
    read_error: bool,
) -> FileParseDiagnostics {
    FileParseDiagnostics {
        file_path: path.into(),
        source,
        lines: lines.into(),
        read_error,
    }
}

pub(crate) struct SessionLogs {
    pub(crate) tmp: tempfile::TempDir,
    pub(crate) claude: PathBuf,
    pub(crate) codex: PathBuf,
    pub(crate) file: PathBuf,
}

impl SessionLogs {
    pub(crate) fn new(root: &str, name: &str) -> Self {
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir(tmp.path().join(root)).unwrap();
        Self {
            claude: tmp.path().join("claude"),
            codex: tmp.path().join("codex"),
            file: tmp.path().join(root).join(name),
            tmp,
        }
    }

    pub(crate) fn with_index(root: &str, name: &str) -> (Self, Connection) {
        let log = Self::new(root, name);
        let conn = log.open_index();
        (log, conn)
    }

    pub(crate) fn open_index(&self) -> Connection {
        db::open_db(&self.tmp.path().join("test.db")).unwrap()
    }

    pub(crate) fn opts(&self, force: bool) -> IndexOptions {
        IndexOptions::for_roots(&self.claude, &self.codex, force)
    }
}

pub(crate) fn capture_warnings<T>(run: impl FnOnce() -> T) -> (T, String) {
    let log = tempfile::NamedTempFile::new().unwrap();
    let subscriber = tracing_subscriber::fmt()
        .with_env_filter(crate::LOG_FILTER_DEFAULT)
        .with_writer(Mutex::new(log.reopen().unwrap()))
        .with_ansi(false)
        .without_time()
        .finish();
    let result = with_default(subscriber, run);
    (result, fs::read_to_string(log.path()).unwrap())
}

pub(crate) fn append_log(path: &Path, contents: &str) {
    let mut file = fs::OpenOptions::new().append(true).open(path).unwrap();
    file.write_all(contents.as_bytes()).unwrap();
}

pub(crate) fn rewrite_with_mtime(path: &Path, body: impl AsRef<[u8]>, mtime: SystemTime) {
    let mut file = File::create(path).unwrap();
    file.write_all(body.as_ref()).unwrap();
    file.set_modified(mtime).unwrap();
}

pub(crate) struct QueryEmbedder<F>(pub(crate) F);

impl<F: Fn(&str) -> Result<Vec<f32>, EmbedError> + Send + Sync> Embed for QueryEmbedder<F> {
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        (self.0)(text)
    }

    fn embed_documents_batch(&self, _: &[&str]) -> Result<Vec<ChunkedEmbedding>, EmbedError> {
        unreachable!("this test embedder only supports queries")
    }
}

#[test]
fn query_embedder_rejects_document_batches() {
    let embedder = QueryEmbedder(|_: &str| Ok(vec![1.0]));
    assert_eq!(embedder.embed_query("query").unwrap(), [1.0]);
    let payload = catch_unwind(|| embedder.embed_documents_batch(&["document"]))
        .err()
        .expect("document batches must panic");
    let message = payload
        .downcast_ref::<&str>()
        .expect("literal panic message");
    assert!(
        message.contains("this test embedder only supports queries"),
        "{message}"
    );
}

pub(crate) fn failing_model() -> Arc<dyn Embed> {
    Arc::new(embedder::MockEmbedder::failing_after(0))
}

pub(crate) fn mock_loader() -> EmbedderLoad {
    Ok(Arc::new(embedder::MockEmbedder::new()))
}

pub(crate) fn command_index(seed: impl FnOnce(&Connection)) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recall.db");
    seed(&open_or_create_db(&path).unwrap());
    (dir, path)
}

pub(crate) const ORPHAN_ID: i64 = 9_999_999;
pub(crate) fn seed_orphan_vector(conn: &Connection) {
    seed_text_vector(conn, ORPHAN_ID, "orphan");
}

pub(crate) fn seed_text_vector(conn: &Connection, chunk: i64, text: &str) {
    let vector = embedder::MockEmbedder::deterministic_vector(text);
    conn.seed_chunk_vector(chunk, 0, &vector);
}

pub(crate) fn seed_unrecorded_vector(conn: &Connection, chunk: i64, sub: Option<i64>, text: &str) {
    let vector = embedder::MockEmbedder::deterministic_vector(text);
    conn.insert_vector(chunk, sub, &vector);
}

pub(crate) fn seed_healthy_index(conn: &Connection) {
    conn.seed_session("s1");
    conn.seed_chunk(1, "healthy chunk");
    seed_unrecorded_vector(conn, 1, Some(0), "healthy chunk");
}

pub(crate) fn bare_empty_db(dir: &Path) -> PathBuf {
    let db_path = dir.join("recall.db");
    drop(rusqlite::Connection::open(&db_path).unwrap());
    db_path
}

pub(crate) fn search_command(query: &str) -> SearchArgs {
    use clap::Parser;
    SearchArgs::try_parse_from(["search", "--", query]).unwrap()
}

pub(crate) fn printed_envelope(out: &CommandOutput) -> serde_json::Value {
    let mut wire = Vec::new();
    write_success(out, true, &mut wire, &mut io::sink()).unwrap();
    serde_json::from_slice(&wire).unwrap()
}

pub(crate) fn printed_json_without_stage_timings(outcome: &CommandOutput) -> serde_json::Value {
    let mut envelope = printed_envelope(outcome);
    counts::remove_stage_timings(&mut envelope);
    envelope
}

pub(crate) fn single_file_embedding_report(
    file_updated: bool,
    saved: u64,
    failed: u64,
    peak_bytes: u64,
    overrides: &[(&str, u64)],
) -> serde_json::Value {
    let updated = u64::from(file_updated);
    let attempted = saved + failed;
    let pages = u64::from(attempted > 0);
    let mut counts = vec![
        ("files_updated", updated),
        ("files_unchanged", 1 - updated),
        ("sessions_chunk_pending", updated),
        ("chunks_created_committed", attempted * updated),
        ("chunks_pending_snapshot", attempted),
        ("chunks_saved", saved),
        ("chunks_failed", failed),
        ("inference_batches", pages),
        ("inference_chunks", attempted),
        ("pending_body_bytes_peak", peak_bytes),
        ("pending_metadata_bytes", 96 * pages),
        ("pending_page_chunks_peak", attempted),
        ("pending_pages", pages),
        ("sessions_stored", 1),
    ];
    counts.extend_from_slice(overrides);
    let warning = format!(
        "{failed} chunk(s) failed to embed (batch inference failed); rerun `recall index` to retry"
    );
    let note = (failed > 0).then_some(warning.as_str());
    counts::index_report(&counts, note.as_slice())
}

pub(crate) fn expected_s1(excerpt: &str, chunk: Option<i64>) -> (serde_json::Value, String) {
    claude::search_results(
        "p",
        excerpt,
        [claude::ExpectedHit {
            id: "s1",
            slug: "slug",
            chunk,
            date: "1970-01-01",
            timestamp: 0,
        }],
    )
}

impl CommandOutput {
    #[track_caller]
    pub(crate) fn assert_clean_output(&self, markdown: &str, data: &serde_json::Value) {
        self.assert_output(markdown, data, false, &[]);
    }

    #[track_caller]
    pub(crate) fn assert_output(
        &self,
        markdown: &str,
        data: &serde_json::Value,
        degraded: bool,
        notes: &[&str],
    ) {
        assert_eq!(self.markdown, markdown);
        assert_eq!(
            printed_envelope(self),
            serde_json::json!({"data":data, "degraded":degraded, "notes":notes})
        );
    }
}

pub(crate) fn stored_session_rows(
    conn: &Connection,
    session: Option<&str>,
) -> [Vec<Vec<SqlValue>>; 5] {
    [
        "SELECT * FROM sessions WHERE ?1 IS NULL OR session_id = ?1 ORDER BY session_id",
        "SELECT rowid, * FROM messages WHERE ?1 IS NULL OR session_id = ?1 ORDER BY rowid",
        "SELECT * FROM qa_chunks WHERE ?1 IS NULL OR session_id = ?1 ORDER BY id",
        "SELECT rowid, chunk_id, sub_idx, embedding FROM vec_chunks WHERE ?1 IS NULL OR chunk_id IN (SELECT id FROM qa_chunks WHERE session_id = ?1) ORDER BY rowid",
        "SELECT * FROM session_files WHERE ?1 IS NULL OR session_id = ?1 ORDER BY session_id, path",
    ].map(|sql| {
        conn.rows(sql, [session], |row| (0..row.as_ref().column_count()).map(|i| row.get(i)).collect())
    })
}

pub(crate) const QUANTIZATION_CASES: [([f32; 4], [i8; 4]); 5] = [
    ([0.1, -0.2, 0.375, -0.375], [30, -60, 113, -113]),
    ([0.5, -0.5, -0.0, 0.0001], [127, -127, 0, 0]),
    (
        [-0.3877, 0.3877, 127.0 / 300.0, -0.001],
        [-116, 116, 127, 0],
    ),
    (
        [0.25, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
        [75, 127, -127, 0],
    ),
    ([0.43, -0.43, 1.0, -1.0], [127, -127, 127, -127]),
];

pub(crate) fn read_column<T: FromSql, C: FromIterator<T>>(
    conn: &Connection,
    sql: &str,
    params: impl Params,
) -> rusqlite::Result<C> {
    db::read_rows(conn, sql, params, |row| row.get(0))
}

pub(crate) trait TestSql: Borrow<Connection> {
    #[track_caller]
    fn query_plan(&self, sql: &str, params: impl Params) -> Vec<String> {
        self.rows(&format!("EXPLAIN QUERY PLAN {sql}"), params, |r| {
            r.get("detail")
        })
    }

    fn strings(&self, sql: &str) -> Vec<String> {
        read_column(self.borrow(), sql, []).unwrap_or_else(|e| panic!("{sql}: {e}"))
    }

    #[track_caller]
    fn assert_strings(&self, sql: &str, expected: &[&str]) {
        assert_eq!(self.strings(sql), expected, "{sql}");
    }

    #[track_caller]
    fn assert_count(&self, from: &str, expected: i64) {
        let count: i64 = self.scalar(&format!("SELECT count(*) FROM {from}"), []);
        assert_eq!(count, expected, "{from}");
    }

    #[track_caller]
    fn scalar<T: FromSql>(&self, sql: &str, params: impl Params) -> T {
        db::read_scalar(self.borrow(), sql, params).unwrap_or_else(|e| panic!("{sql}: {e}"))
    }

    #[track_caller]
    fn batch(&self, sql: &str) {
        self.borrow()
            .execute_batch(sql)
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
    }

    #[track_caller]
    fn run(&self, sql: &str, params: impl Params) -> usize {
        self.borrow()
            .execute(sql, params)
            .unwrap_or_else(|e| panic!("{sql}: {e}"))
    }
    #[track_caller]
    fn rows<T>(
        &self,
        sql: &str,
        params: impl Params,
        decode: impl FnMut(&Row) -> rusqlite::Result<T>,
    ) -> Vec<T> {
        db::read_rows(self.borrow(), sql, params, decode).unwrap_or_else(|e| panic!("{sql}: {e}"))
    }

    fn drop_message_ranges(&self) {
        self.batch(
            "ALTER TABLE sessions DROP COLUMN message_rowid_lo;
                    ALTER TABLE sessions DROP COLUMN message_rowid_hi;",
        );
    }

    fn set_message_range(&self, id: &str, lo: Option<i64>, hi: Option<i64>) {
        self.run("UPDATE sessions SET message_rowid_lo = ?2, message_rowid_hi = ?3 WHERE session_id = ?1", (id, lo, hi));
    }

    fn seed_session(&self, session_id: &str) {
        self.run(
        "INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime) VALUES (?1, 'claude', '/f', '/p', 'slug', 0, 0.0)",
        [session_id],
    );
    }

    fn seed_message<'a>(&self, sid: impl Into<Option<&'a str>>, role: &str, text: &str) -> i64 {
        self.run(
            "INSERT INTO messages (session_id, role, text) VALUES (?1, ?2, ?3)",
            rusqlite::params![sid.into(), role, text],
        );
        self.borrow().last_insert_rowid()
    }

    fn seed_session_file(&self, session_id: &str, path: &str) {
        self.run(
            "INSERT INTO session_files (session_id, path) VALUES (?1, ?2)",
            [session_id, path],
        );
    }

    fn seed_pending_chunks(&self, bodies: impl IntoIterator<Item = impl AsRef<str>>) {
        self.seed_session("s1");
        for (id, body) in (1_i64..).zip(bodies) {
            self.seed_chunk(id, body.as_ref());
        }
    }

    fn seed_chunk(&self, id: i64, content: &str) {
        self.run(
            "INSERT INTO qa_chunks (id, session_id, content, timestamp) VALUES (?1, 's1', ?2, 0)",
            rusqlite::params![id, content],
        );
    }

    fn insert_vector(&self, chunk: i64, sub: Option<i64>, vector: &[f32]) {
        let (bytes, parameter) = db::vector_storage(self.borrow())
            .unwrap()
            .bind_vector(vector);
        self.run(
            &format!(
                "INSERT INTO vec_chunks (embedding, chunk_id, sub_idx) VALUES ({parameter}, ?, ?)"
            ),
            rusqlite::params![bytes, chunk, sub],
        );
    }

    fn seed_chunk_vector(&self, chunk_id: i64, sub_idx: i64, embedding: &[f32]) {
        self.insert_vector(chunk_id, Some(sub_idx), embedding);
        self.run(
            "UPDATE qa_chunks SET vec_rowid_lo = coalesce(vec_rowid_lo, ?1), vec_rowid_hi = ?1 \
         WHERE id = ?2",
            rusqlite::params![self.borrow().last_insert_rowid(), chunk_id],
        );
    }
}

impl TestSql for Connection {}
