use super::*;

const STARTED: &str = "index: compaction: started (not yet complete)";
const COMPLETE: &str = "index: compaction: complete";

fn free_pages(conn: &Connection) -> i64 {
    conn.query_row("PRAGMA freelist_count", [], |r| r.get(0))
        .unwrap()
}

fn compaction_lines(lines: &[String]) -> Vec<String> {
    index_observer::stable_lines(lines)
        .into_iter()
        .filter(|line| line.starts_with("index: compaction:") || line.starts_with("warning: "))
        .collect()
}

impl SessionIndex {
    fn with_free_pages(files: usize) -> (Self, Connection) {
        let index = Self::empty();
        fs::create_dir(&index.claude).unwrap();
        for n in 0..files {
            index.write(
                &format!("session-{n}.jsonl"),
                &format!("compaction probe {n}"),
            );
        }
        let conn = index.db();
        conn.execute_batch(
            "CREATE TABLE junk (body BLOB);
             WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 64)
             INSERT INTO junk SELECT randomblob(65536) FROM n;
             DROP TABLE junk;",
        )
        .unwrap();
        assert!(free_pages(&conn) > 0, "the fixture must leave free pages");
        (index, conn)
    }

    fn wal_bytes(&self) -> u64 {
        fs::metadata(self.root.path().join("recall.db-wal"))
            .unwrap()
            .len()
    }

    fn recorded(
        &self,
        force: bool,
        model: impl FnOnce() -> Result<Arc<dyn Embed>, DegradedReason>,
    ) -> (Result<CommandOutput>, Vec<String>) {
        let (observer, lines) = index_observer::recording();
        let outcome = index_and_report_observed(
            &Some(self.db_path()),
            &self.opts(force),
            model,
            embedder::EmbedOptions::default(),
            observer,
        );
        (outcome, compaction_lines(&lines.borrow()))
    }
}

#[test]
fn incremental_compaction_requires_500_committed_files() {
    for files in [499, 500] {
        let (index, conn) = SessionIndex::with_free_pages(files);
        if files == 499 {
            fs::write(index.claude.join("empty.jsonl"), "").unwrap();
        }
        let (outcome, lines) = index.recorded(false, missing_model);
        let observations = &outcome.unwrap().data["observations"];
        assert_eq!(observations["counts"]["files_discovered"], 500);
        assert_eq!(observations["counts"]["files_updated_committed"], files);
        if files == 500 {
            assert_eq!(lines, [STARTED, COMPLETE]);
            assert_eq!(free_pages(&conn), 0);
            assert_eq!(index.wal_bytes(), 0);
            assert!(observations["seconds"]["compaction"].is_number());
        } else {
            assert!(lines.is_empty(), "{lines:?}");
            assert!(free_pages(&conn) > 0);
            assert!(observations["seconds"].get("compaction").is_none());
        }
    }
}

#[test]
fn rebuild_that_fails_to_save_embeddings_does_not_compact() {
    let (index, conn) = SessionIndex::with_free_pages(1);
    conn.execute_batch(
        "CREATE TRIGGER fail_embedding_save BEFORE UPDATE OF vec_rowid_lo ON qa_chunks
         WHEN NEW.vec_rowid_lo IS NOT NULL
         BEGIN SELECT RAISE(ABORT, 'injected embedding save failure'); END;",
    )
    .unwrap();
    let (outcome, lines) = index.recorded(true, mock_loader);
    let error = outcome.expect_err("the embedding save must fail");
    assert!(
        format!("{error:#}").contains("injected embedding save failure"),
        "{error:#}"
    );
    assert!(lines.is_empty(), "{lines:?}");
    assert!(free_pages(&conn) > 0);
}

#[test]
fn rebuild_preserves_the_same_index_and_output_when_vacuum_fails() {
    let [clean, failed] = [false, true].map(|poisoned| {
        let (index, conn) = SessionIndex::with_free_pages(1);
        if poisoned {
            conn.execute_batch(
                "CREATE TABLE vacuum_poison (x);
                 CREATE INDEX vacuum_poison_idx ON vacuum_poison (x);
                 PRAGMA writable_schema = ON;
                 UPDATE sqlite_master SET sql = 'CREATE INDEX vacuum_poison_idx ON vacuum_poison (no_such_fn(x))'
                     WHERE name = 'vacuum_poison_idx';
                 PRAGMA writable_schema = OFF;",
            ).unwrap();
        }
        let (outcome, lines) = index.recorded(true, mock_loader);
        let out = outcome.expect("a failed compaction must not fail the run");
        assert_eq!(out.data["embedded"], 1);
        assert_eq!(out.data["observations"]["counts"]["files_updated_committed"], 1);
        assert!(out.data["observations"]["seconds"]["compaction"].is_number());
        if poisoned {
            assert!(free_pages(&conn) > 0);
            assert_eq!(lines, [
                STARTED, "index: compaction: failed; indexed data kept uncompacted",
                "warning: could not compact the index (no such function: no_such_fn: Error code 1: SQL logic error); indexed sessions and embeddings are kept, and the next `recall rebuild` or `recall index` that ingests 500 or more files compacts it again",
            ]);
        } else {
            assert_eq!(free_pages(&conn), 0);
            assert_eq!(index.wal_bytes(), 0);
            assert_eq!(lines, [STARTED, COMPLETE]);
        }
        assert_eq!(collect_strings(&conn, "SELECT text FROM messages"), ["compaction probe 0"]);
        let vectors = index.stored_vectors();
        assert_eq!(vectors.len(), 1);
        (printed_json_without_stage_timings(&out), vectors)
    });
    assert_eq!(clean, failed);
}

#[test]
fn a_reader_keeps_its_vector_and_wal_after_vacuum_frees_pages() {
    let (index, conn) = SessionIndex::with_free_pages(1);
    index.embed_first();
    let mut reader = index.db();
    let snapshot = reader.transaction().unwrap();
    let vector_sql = "SELECT hex(embedding) FROM vec_chunks";
    let before = collect_strings(&snapshot, vector_sql);
    assert_eq!(before.len(), 1);
    conn.busy_timeout(Duration::from_millis(50)).unwrap();
    let (observer, lines) = index_observer::recording();

    compact_index(&conn, &observer);

    assert_eq!(free_pages(&conn), 0);
    assert!(index.wal_bytes() > 0);
    assert_eq!(collect_strings(&snapshot, vector_sql), before);
    assert_eq!(collect_strings(&conn, vector_sql), before);
    assert_eq!(
        compaction_lines(&lines.borrow()),
        [
            STARTED,
            "index: compaction: compacted; write-ahead log not emptied",
            "warning: compacted the index, but could not empty its write-ahead log because another connection is still reading it; searches may stay slower until the next `recall index` writes to the index",
        ]
    );
    snapshot.commit().unwrap();
}
