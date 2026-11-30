use super::*;

fn seed_numbered_sessions(claude_dir: &Path, count: usize) {
    fs::create_dir_all(claude_dir).unwrap();
    for n in 0..count {
        fs::write(
            claude_dir.join(format!("session-{n}.jsonl")),
            format!(
                r#"{{"type":"user","cwd":"/proj","message":{{"role":"user","content":"compaction probe {n}"}},"timestamp":"2026-03-01T00:00:00Z"}}"#
            ),
        )
        .unwrap();
    }
}

fn create_free_pages(db_path: &Path) {
    let conn = open_db(db_path).unwrap();
    conn.execute_batch(
        "CREATE TABLE junk (body BLOB);
         WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 64)
         INSERT INTO junk SELECT randomblob(65536) FROM n;
         DROP TABLE junk;",
    )
    .unwrap();
    assert!(free_pages(db_path) > 0, "the fixture must leave free pages");
}

fn free_pages(db_path: &Path) -> i64 {
    Connection::open(db_path)
        .unwrap()
        .query_row("PRAGMA freelist_count", [], |r| r.get(0))
        .unwrap()
}

fn idle_reader(db_path: &Path) -> Connection {
    let reader = Connection::open(db_path).unwrap();
    reader
        .query_row("SELECT count(*) FROM sqlite_master", [], |r| {
            r.get::<_, i64>(0)
        })
        .unwrap();
    reader
}

fn wal_bytes(db_path: &Path) -> u64 {
    let mut wal = db_path.as_os_str().to_owned();
    wal.push("-wal");
    fs::metadata(wal).unwrap().len()
}

fn compaction_lines(lines: &[String]) -> Vec<String> {
    index_observer::stable_lines(lines)
        .into_iter()
        .filter(|line| line.starts_with("index: compaction:"))
        .collect()
}

const COMPACTION_COMPLETE: [&str; 2] = [
    "index: compaction: started (not yet complete)",
    "index: compaction: complete",
];

impl SessionIndex {
    fn with_free_pages(files: usize) -> Self {
        let index = Self::empty();
        create_free_pages(&index.db_path());
        seed_numbered_sessions(&index.claude, files);
        index
    }

    fn recorded(
        &self,
        force: bool,
        model: impl FnOnce() -> Result<Arc<dyn Embed>, DegradedReason>,
    ) -> (Result<IndexOutcome>, Vec<String>) {
        let (observer, lines) = index_observer::recording();
        let outcome = index_and_report_observed(
            &Some(self.db_path()),
            &self.opts(force),
            model,
            embedder::EmbedOptions::default(),
            &observer,
        );
        let lines = lines.borrow().clone();
        (outcome, lines)
    }
}

#[test]
fn committed_file_count_and_rebuild_control_compaction() {
    for (files, rebuild, compacted) in [(499, false, false), (500, false, true), (1, true, true)] {
        let index = SessionIndex::with_free_pages(files);
        let db = index.db_path();
        let _reader = idle_reader(&db);
        let loader = if rebuild { mock_loader } else { missing_model };
        let (outcome, lines) = index.recorded(rebuild, loader);
        let outcome = outcome.unwrap();
        assert_eq!(
            outcome.observations["counts"]["files_updated_committed"],
            files
        );
        if rebuild {
            assert!(matches!(
                outcome.embed,
                EmbedPass::Ran(embedder::EmbedResult { embedded: 1, .. })
            ));
        }
        assert_eq!(free_pages(&db) == 0, compacted, "{files} files");
        assert_eq!(
            outcome.observations["seconds"]["compaction"]
                .as_f64()
                .is_some(),
            compacted
        );
        if compacted {
            assert_eq!(wal_bytes(&db), 0);
            assert_eq!(compaction_lines(&lines), COMPACTION_COMPLETE);
        } else {
            assert!(compaction_lines(&lines).is_empty(), "{lines:#?}");
            assert!(outcome.observations["seconds"].get("compaction").is_none());
        }
    }
}

#[test]
fn rebuild_that_fails_to_save_embeddings_does_not_compact() {
    let index = SessionIndex::with_free_pages(1);
    let db_path = index.db_path();
    open_db(&db_path)
        .unwrap()
        .execute_batch(
            "CREATE TRIGGER fail_embedding_save BEFORE UPDATE OF vec_rowid_lo ON qa_chunks
             WHEN NEW.vec_rowid_lo IS NOT NULL
             BEGIN SELECT RAISE(ABORT, 'injected embedding save failure'); END;",
        )
        .unwrap();

    let (outcome, lines) = index.recorded(true, mock_loader);

    let error = outcome.err().expect("the embedding save must fail");
    assert!(
        format!("{error:#}").contains("injected embedding save failure"),
        "{error:#}"
    );
    assert!(compaction_lines(&lines).is_empty(), "{lines:#?}");
    assert!(free_pages(&db_path) > 0);
}

fn poison_vacuum(db_path: &Path) {
    open_db(db_path)
        .unwrap()
        .execute_batch(
            "CREATE TABLE vacuum_poison (x);
             CREATE INDEX vacuum_poison_idx ON vacuum_poison (x);
             PRAGMA writable_schema = ON;
             UPDATE sqlite_master SET sql = 'CREATE INDEX vacuum_poison_idx ON vacuum_poison (no_such_fn(x))'
                 WHERE name = 'vacuum_poison_idx';
             PRAGMA writable_schema = OFF;",
        )
        .unwrap();
}

#[test]
fn rebuild_whose_compaction_fails_succeeds_with_the_same_result_and_one_warning_line() {
    let run = |poisoned: bool| {
        let index = SessionIndex::with_free_pages(1);
        let db_path = index.db_path();
        if poisoned {
            poison_vacuum(&db_path);
        }
        let (outcome, lines) = index.recorded(true, mock_loader);
        let outcome = outcome.expect("a failed compaction must not fail the run");
        let vectors = vec_chunk_count(&Connection::open(&db_path).unwrap());
        (
            printed_json_without_stage_timings(&outcome),
            lines,
            vectors,
            index,
        )
    };
    let (clean_json, clean_lines, clean_vectors, _clean_index) = run(false);
    let (failed_json, failed_lines, failed_vectors, failed_index) = run(true);

    assert_eq!(failed_json, clean_json);
    assert_eq!(failed_json["data"]["embedded"], 1);
    assert_eq!(failed_vectors, clean_vectors);
    assert_eq!(compaction_lines(&clean_lines), COMPACTION_COMPLETE);
    assert_eq!(
        compaction_lines(&failed_lines),
        [
            "index: compaction: started (not yet complete)",
            "index: compaction: failed; indexed data kept uncompacted",
        ]
    );
    let warnings: Vec<&String> = failed_lines
        .iter()
        .filter(|line| line.starts_with("warning: "))
        .collect();
    assert_eq!(
        warnings,
        [
            "warning: could not compact the index (no such function: no_such_fn: Error code 1: SQL logic error); indexed sessions and embeddings are kept, and the next `recall rebuild` or `recall index` that ingests 500 or more files compacts it again"
        ]
    );
    assert!(
        !clean_lines.iter().any(|line| line.starts_with("warning: ")),
        "{clean_lines:#?}"
    );
    assert!(free_pages(&failed_index.db_path()) > 0);
}

#[test]
fn compaction_while_another_connection_reads_frees_pages_and_reports_the_wal_was_not_emptied() {
    let dir = tempfile::TempDir::new().unwrap();
    let db_path = dir.path().join("recall.db");
    create_free_pages(&db_path);
    let conn = open_db(&db_path).unwrap();
    conn.busy_timeout(Duration::from_millis(50)).unwrap();
    let reader = Connection::open(&db_path).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    reader
        .query_row("SELECT count(*) FROM sessions", [], |r| r.get::<_, i64>(0))
        .unwrap();
    let (observer, lines) = index_observer::recording();

    compact_index(&conn, &observer);

    let free: i64 = conn
        .query_row("PRAGMA freelist_count", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        free, 0,
        "VACUUM itself completes while the reader stays open"
    );
    assert!(wal_bytes(&db_path) > 0);
    let lines = lines.borrow().clone();
    assert_eq!(
        compaction_lines(&lines),
        [
            "index: compaction: started (not yet complete)",
            "index: compaction: compacted; write-ahead log not emptied",
        ]
    );
    let warnings: Vec<&String> = lines
        .iter()
        .filter(|line| line.starts_with("warning: "))
        .collect();
    assert_eq!(
        warnings,
        [
            "warning: compacted the index, but could not empty its write-ahead log because another connection is still reading it; searches may stay slower until the next `recall index` writes to the index"
        ]
    );
    reader.execute_batch("COMMIT").unwrap();
}
