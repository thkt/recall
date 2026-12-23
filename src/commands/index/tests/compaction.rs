use super::*;

const STARTED: &str = "index: compaction: started (not yet complete)";
const COMPLETE: &str = "index: compaction: complete";

fn free_pages(conn: &Connection) -> i64 {
    conn.scalar("PRAGMA freelist_count", [])
}

fn compaction_lines(lines: &[String]) -> Vec<String> {
    index_observer::stable_lines(lines)
        .into_iter()
        .filter(|line| line.starts_with("index: compaction:"))
        .map(str::to_owned)
        .collect()
}

impl SessionLogs {
    fn with_free_pages(files: usize) -> (Self, Connection) {
        let index = Self::new("claude", "s1.jsonl");
        for n in 0..files {
            index.write(
                &format!("session-{n}.jsonl"),
                &format!("compaction probe {n}"),
            );
        }
        let conn = index.db();
        conn.batch(
            "CREATE TABLE junk (body BLOB);
             INSERT INTO junk VALUES (zeroblob(1024 * 1024));
             DROP TABLE junk;",
        );
        assert!(free_pages(&conn) > 0, "the fixture must leave free pages");
        (index, conn)
    }

    fn wal_bytes(&self) -> u64 {
        fs::metadata(self.tmp.path().join("recall.db-wal"))
            .unwrap()
            .len()
    }

    fn recorded(
        &self,
        force: bool,
        model: impl FnOnce() -> EmbedderLoad + Send,
    ) -> (Result<CommandOutput>, Vec<String>) {
        let (observer, lines) = index_observer::recording();
        let outcome = self.run_observed(force, model, observer);
        (outcome, compaction_lines(&lines.borrow()))
    }
}

#[test]
fn incremental_compaction_requires_500_committed_files() {
    for files in [499, 500] {
        let (index, conn) = SessionLogs::with_free_pages(files);
        if files == 499 {
            fs::write(index.claude.join("empty.jsonl"), "").unwrap();
        }
        let (outcome, lines) = index.recorded(false, missing_model);
        let outcome = outcome.unwrap();
        let observations = &outcome.json()["observations"];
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
    let (index, conn) = SessionLogs::with_free_pages(1);
    conn.batch(
        "CREATE TRIGGER fail_embedding_save BEFORE UPDATE OF embedded ON qa_chunks
         WHEN NEW.embedded = 1
         BEGIN SELECT RAISE(ABORT, 'injected embedding save failure'); END;",
    );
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
        let (index, conn) = SessionLogs::with_free_pages(1);
        if poisoned {
            conn.batch("CREATE TABLE vacuum_poison (x);
                 CREATE INDEX vacuum_poison_idx ON vacuum_poison (x);
                 PRAGMA writable_schema = ON;
                 UPDATE sqlite_master SET sql = 'CREATE INDEX vacuum_poison_idx ON vacuum_poison (no_such_fn(x))'
                     WHERE name = 'vacuum_poison_idx';
                 PRAGMA writable_schema = OFF;");
        }
        let (outcome, lines) = index.recorded(true, mock_loader);
        let mut out = outcome.expect("a failed compaction must not fail the run");
        assert_eq!(out.json()["embedded"], 1);
        assert_eq!(out.json()["observations"]["counts"]["files_updated_committed"], 1);
        assert!(out.json()["observations"]["seconds"]["compaction"].is_number());
        if poisoned {
            assert!(free_pages(&conn) > 0);
            assert_eq!(lines, [STARTED, "index: compaction: failed; indexed data kept uncompacted"]);
            assert!(!out.degraded);
            assert!(out.notes.pop().unwrap().contains("could not compact the index"));
        } else {
            assert_eq!(free_pages(&conn), 0);
            assert_eq!(index.wal_bytes(), 0);
            assert_eq!(lines, [STARTED, COMPLETE]);
        }
        conn.assert_strings("SELECT text FROM messages", &["compaction probe 0"]);
        let vectors = embeddings(&conn);
        assert!(matches!(vectors.as_slice(), [(_, Blob(_))]));
        (printed_json_without_stage_timings(&out), vectors)
    });
    assert_eq!(clean, failed);
}

#[test]
fn a_reader_keeps_its_vector_and_wal_after_vacuum_frees_pages() {
    let (index, conn) = SessionLogs::with_free_pages(1);
    index.embed_first();
    let mut reader = index.db();
    let snapshot = reader.transaction().unwrap();
    let vector_sql = "SELECT hex(embedding) FROM vec_chunks";
    let before = snapshot.strings(vector_sql);
    assert_eq!(before.len(), 1);
    conn.busy_timeout(Duration::from_millis(50)).unwrap();
    let (observer, lines) = index_observer::recording();

    let note = compact_index(&conn, &observer).unwrap();
    assert!(note.contains("another connection is still reading"));

    assert_eq!(free_pages(&conn), 0);
    assert!(index.wal_bytes() > 0);
    assert_eq!(snapshot.strings(vector_sql), before);
    assert_eq!(conn.strings(vector_sql), before);
    assert_eq!(
        compaction_lines(&lines.borrow()),
        [
            STARTED,
            "index: compaction: compacted; write-ahead log not emptied",
        ]
    );
    snapshot.commit().unwrap();
}
