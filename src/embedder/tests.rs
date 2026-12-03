use std::rc::{Rc, Weak};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::db::{
    collect_strings, open_db, seed_chunk, seed_chunk_vector, seed_session, setup_test_db,
};
use crate::embedding::EMBEDDING_DIMS;
use crate::index_observer::{recording, stable_lines};
use crate::test_support::vec_chunk_count;
use rusqlite::types::Type;

pub(crate) fn embed_pending(conn: &mut Connection, embedder: &dyn Embed) -> Result<EmbedResult> {
    observe(conn, embedder, None, &Observer::default())
}

fn observe(
    conn: &mut Connection,
    embedder: &dyn Embed,
    progress: Option<&dyn Fn(usize, usize)>,
    observer: &Observer,
) -> Result<EmbedResult> {
    embed_pending_observed(conn, embedder, progress, &EmbedOptions::default(), observer)
}

fn assert_settled_counts(
    observer: &Observer,
    saved: usize,
    failed: usize,
    stale: usize,
    save_failed: usize,
) {
    let counts = &observer.snapshot()["counts"];
    let remaining = failed + stale + save_failed;
    for (key, expected) in [
        ("chunks_pending_snapshot", saved + remaining),
        ("chunks_remaining_snapshot", remaining),
        ("chunks_saved", saved),
        ("chunks_failed", failed),
        ("chunks_stale", stale),
        ("chunks_save_failed", save_failed),
        ("chunks_unattempted", 0),
    ] {
        assert_eq!(counts[key], expected, "{key}");
    }
}

fn logged_counts(line: &str) -> serde_json::Value {
    serde_json::from_str(
        line.strip_prefix("index: embedding counts: ")
            .expect("embedding counts event"),
    )
    .unwrap()
}

#[derive(Debug)]
pub(crate) struct MockEmbedder {
    call_count: AtomicUsize,
    fail_after: Option<usize>,
    max_batch: usize,
    fail_on_texts: Vec<String>,
    captured_options: Mutex<Vec<EmbedOptions>>,
    vectors_per_text: usize,
}

impl MockEmbedder {
    pub(crate) fn new() -> Self {
        Self {
            call_count: AtomicUsize::new(0),
            fail_after: None,
            max_batch: usize::MAX,
            fail_on_texts: Vec::new(),
            captured_options: Mutex::new(Vec::new()),
            vectors_per_text: 1,
        }
    }

    pub(crate) fn failing_after(n: usize) -> Self {
        Self {
            fail_after: Some(n),
            ..Self::new()
        }
    }

    pub(crate) fn failing_on_text(text: &str) -> Self {
        Self::failing_on_texts(&[text])
    }

    pub(crate) fn failing_on_texts(texts: &[&str]) -> Self {
        Self {
            fail_on_texts: texts.iter().map(|text| (*text).to_owned()).collect(),
            ..Self::new()
        }
    }

    pub(crate) fn with_vectors_per_text(vectors_per_text: usize) -> Self {
        Self {
            vectors_per_text,
            ..Self::new()
        }
    }

    pub(crate) fn calls(&self) -> usize {
        self.call_count.load(Ordering::SeqCst)
    }

    pub(crate) fn captured_batch_options(&self) -> Vec<EmbedOptions> {
        self.captured_options.lock().unwrap().clone()
    }

    fn inference_error(message: String) -> EmbedError {
        EmbedError::Inference {
            message,
            source: None,
        }
    }

    pub(crate) fn deterministic_vector(text: &str) -> Vec<f32> {
        let dims = EMBEDDING_DIMS;
        let mut v = vec![0.0f32; dims];
        for (i, b) in text.bytes().enumerate() {
            v[i % dims] += b as f32;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        }
        v
    }
}

impl Embed for MockEmbedder {
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let count = self.call_count.fetch_add(1, Ordering::SeqCst);
        if self.fail_after.is_some_and(|limit| count >= limit) {
            return Err(Self::inference_error("mock failure".to_owned()));
        }
        Ok(Self::deterministic_vector(text))
    }

    fn embed_document(&self, text: &str) -> Result<ChunkedEmbedding, EmbedError> {
        let count = self.call_count.fetch_add(1, Ordering::SeqCst);
        if self.fail_after.is_some_and(|limit| count >= limit) {
            return Err(Self::inference_error("mock failure".to_owned()));
        }
        ChunkedEmbedding::try_new(
            (0..self.vectors_per_text)
                .map(|sub_idx| match sub_idx {
                    0 => Self::deterministic_vector(text),
                    _ => Self::deterministic_vector(&format!("{text}#{sub_idx}")),
                })
                .collect(),
        )
    }

    fn embed_documents_batch(
        &self,
        texts: &[&str],
        options: &EmbedOptions,
    ) -> Result<Vec<ChunkedEmbedding>, EmbedError> {
        self.captured_options.lock().unwrap().push(*options);
        if texts.len() > self.max_batch {
            return Err(Self::inference_error("batch too large".to_owned()));
        }
        if let Some(poison) = self
            .fail_on_texts
            .iter()
            .find(|poison| texts.contains(&poison.as_str()))
        {
            return Err(Self::inference_error(format!("poison text: {poison}")));
        }
        texts.iter().map(|t| self.embed_document(t)).collect()
    }
}

fn seed_chunks(conn: &Connection, count: usize, content: impl Fn(i64) -> String) {
    seed_session(conn, "s1");
    for id in 1..=count as i64 {
        seed_chunk(conn, id, &content(id));
    }
}

#[test]
fn successful_batches_survive_a_poison_batch_and_failed_chunks_retry() {
    let (_dir, mut conn) = setup_test_db();
    seed_chunks(&conn, 1024, |id| format!("content_{id:04}"));
    seed_chunk(&conn, 1025, "x");

    let poisoned = MockEmbedder::failing_on_text("x");
    let (observer, lines) = recording();
    let first = observe(&mut conn, &poisoned, None, &observer).unwrap();
    let counts = observer.snapshot()["counts"].clone();
    assert_settled_counts(&observer, 1024, 1, 0, 0);
    assert!(
        !lines
            .borrow()
            .iter()
            .any(|line| line.contains("poison text"))
    );
    assert_eq!(
        lines
            .borrow()
            .iter()
            .filter(|line| line.contains("embedding_db_save: committed"))
            .count(),
        15
    );
    assert_eq!((first.embedded, first.failed_count), (1024, 1));
    assert_eq!(vec_chunk_count(&conn), 1024);
    assert_eq!(pending_count(&conn).unwrap(), 1);

    assert_eq!(counts["pending_pages"], 2);
    assert_eq!(counts["inference_chunks"], 1279);
    assert_eq!(counts["inference_batches"], 23);
    let second = embed_pending(&mut conn, &MockEmbedder::new()).unwrap();
    assert_eq!((second.embedded, second.failed_count), (1, 0));
    let missing: i64 = conn.query_row(
        "SELECT count(*) FROM qa_chunks c WHERE NOT EXISTS (SELECT 1 FROM vec_chunks v WHERE v.chunk_id = c.id)",
        [], |row| row.get(0),
    ).unwrap();
    assert_eq!(missing, 0);
}

#[test]
fn batch_splitting_stops_after_two_failures_and_retries_only_the_failing_half() {
    for (size, broken, batches, failed) in [
        (1, MockEmbedder::failing_after(0), 1, 1),
        (128, MockEmbedder::failing_after(0), 3, 128),
        (
            128,
            MockEmbedder::failing_on_texts(&["content_0001", "content_0128"]),
            3,
            128,
        ),
        (128, MockEmbedder::failing_on_text("content_0128"), 15, 1),
        (
            128,
            MockEmbedder {
                max_batch: 64,
                ..MockEmbedder::new()
            },
            3,
            0,
        ),
    ] {
        let (_dir, mut conn) = setup_test_db();
        seed_chunks(&conn, size, |id| format!("content_{id:04}"));
        let observer = Rc::new_cyclic(|weak: &Weak<Observer>| {
            let observer = weak.clone();
            Observer::with_reporter(move |line| {
                let inference = line.starts_with("index: inference:");
                if inference || line.contains("embedding_db_save: started") {
                    let counts = &observer.upgrade().unwrap().snapshot()["counts"];
                    let unattempted = if inference && counts["inference_batches"] == 1 {
                        size
                    } else {
                        0
                    };
                    assert_eq!(counts["chunks_unattempted"], unattempted, "{line}");
                }
            })
        });
        let result = observe(&mut conn, &broken, None, &observer).unwrap();
        assert_eq!(observer.snapshot()["counts"]["inference_batches"], batches);
        assert_eq!(
            (result.embedded, result.failed_count),
            (size - failed, failed)
        );
        assert_eq!(vec_chunk_count(&conn), (size - failed) as i64);
        assert_eq!(pending_count(&conn).unwrap(), failed);
    }
}

struct AfterInference<F: Fn(&mut Vec<ChunkedEmbedding>)>(F);

impl<F: Fn(&mut Vec<ChunkedEmbedding>) + Send + Sync> Embed for AfterInference<F> {
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        MockEmbedder::new().embed_query(text)
    }

    fn embed_document(&self, text: &str) -> Result<ChunkedEmbedding, EmbedError> {
        MockEmbedder::new().embed_document(text)
    }

    fn embed_documents_batch(
        &self,
        texts: &[&str],
        options: &EmbedOptions,
    ) -> Result<Vec<ChunkedEmbedding>, EmbedError> {
        let mut result = MockEmbedder::new().embed_documents_batch(texts, options)?;
        (self.0)(&mut result);
        Ok(result)
    }
}

#[test]
fn incomplete_batch_leaves_its_chunks_pending() {
    let (_dir, mut conn) = setup_test_db();
    seed_chunks(&conn, 2, |id| format!("document {id}"));
    let result = embed_pending(
        &mut conn,
        &AfterInference(|vectors| {
            vectors.pop();
        }),
    )
    .unwrap();
    assert_eq!((result.embedded, result.failed_count), (0, 2));
    assert_eq!(pending_count(&conn).unwrap(), 2);
    assert_eq!(vec_chunk_count(&conn), 0);
}

fn saved_vector(conn: &Connection, id: i64) -> (i64, Vec<u8>) {
    conn.query_row(
        "SELECT rowid, embedding FROM vec_chunks WHERE chunk_id = ?1",
        [id],
        |row| row.try_into(),
    )
    .unwrap()
}

fn assert_vectors_match_current_content(conn: &Connection) {
    let mut stmt = conn
        .prepare(
            "SELECT v.embedding, c.content, v.sub_idx FROM vec_chunks v \
             LEFT JOIN qa_chunks c ON c.id = v.chunk_id",
        )
        .unwrap();
    let rows = stmt.query_map([], |row| row.try_into()).unwrap();
    for row in rows {
        let (bytes, content, sub_idx): (Vec<u8>, String, i64) = row.unwrap();
        assert_eq!(
            bytes,
            quantize_int8(&MockEmbedder::deterministic_vector(&content))
        );
        assert_eq!(sub_idx, 0);
    }
}

#[test]
fn interrupted_inference_saves_only_unchanged_generations_and_preserves_newer_vectors() {
    let (dir, mut conn) = setup_test_db();
    seed_chunks(&conn, 7, |id| {
        if id == 1 {
            "unchanged input that sorts last".to_owned()
        } else {
            format!("old {id}")
        }
    });
    let other_saved = Mutex::new(None);
    let embedder = AfterInference(|_| {
        let mut other = open_db(&dir.path().join("test.db")).unwrap();
        let tx = other.transaction().unwrap();
        tx.execute_batch(
            "UPDATE qa_chunks SET content = 'updated content' WHERE id = 2;
             DELETE FROM qa_chunks WHERE id IN (3, 4, 5, 7);
             INSERT INTO qa_chunks (id, session_id, content) VALUES
                (4, 's1', 'replacement content'), (5, 's1', 'old 5'),
                (7, 's1', 'another worker saved this');",
        )
        .unwrap();
        tx.commit().unwrap();
        seed_chunk_vector(
            &other,
            7,
            0,
            &MockEmbedder::deterministic_vector("another worker saved this"),
        );
        *other_saved.lock().unwrap() = Some(saved_vector(&other, 7));
    });
    let progress = Mutex::new(Vec::new());
    let observer = Observer::default();
    let result = observe(
        &mut conn,
        &embedder,
        Some(&|done, total| progress.lock().unwrap().push((done, total))),
        &observer,
    )
    .unwrap();
    assert_eq!((result.embedded, result.failed_count), (2, 0));
    assert_eq!(*progress.lock().unwrap(), vec![(2, 7)]);
    assert_settled_counts(&observer, 2, 0, 5, 0);
    assert_eq!(
        Some(saved_vector(&conn, 7)),
        other_saved.into_inner().unwrap()
    );
    assert_vectors_match_current_content(&conn);
    let mut pending: Vec<_> = pending_snapshot(&conn)
        .unwrap()
        .iter()
        .map(|c| c.id)
        .collect();
    pending.sort_unstable();
    assert_eq!(pending, vec![2, 4, 5]);
    assert_eq!(pending_count(&conn).unwrap(), 3);
    let retry = embed_pending(&mut conn, &MockEmbedder::new()).unwrap();
    assert_eq!(retry.embedded, 3);
    assert_eq!(pending_count(&conn).unwrap(), 0);
    assert_vectors_match_current_content(&conn);
}

#[test]
fn overlapping_index_processes_keep_vectors_for_the_replacement_text() {
    use std::env;
    use std::fs;
    use std::path::Path;
    use std::process::{Child, Command};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    use crate::commands::index::index_and_report_with;
    use crate::indexer::IndexOptions;

    fn wait_until(mut ready: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !ready() {
            assert!(Instant::now() < deadline, "index process barrier timed out");
            thread::sleep(Duration::from_millis(10));
        }
    }

    struct Worker(Child);
    impl Drop for Worker {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    fn write_session(root: &Path, text: &str) {
        fs::write(root.join("claude/session.jsonl"), format!(
            "{{\"type\":\"user\",\"cwd\":\"/synthetic\",\"message\":{{\"role\":\"user\",\"content\":\"{text}\"}},\"timestamp\":\"2026-09-20T00:00:00Z\"}}\n"
        )).unwrap();
    }

    fn index(root: &Path, embedder: Arc<dyn Embed>, expected_embedded: usize) {
        let result = index_and_report_with(
            &Some(root.join("race.db")),
            &IndexOptions {
                force: true,
                ..IndexOptions::incremental(&root.join("claude"), &root.join("codex"))
            },
            || Ok(embedder),
        )
        .unwrap();
        assert_eq!(result.data["embedded"], expected_embedded);
        assert_eq!(result.data["failed_count"], 0);
        assert_eq!(result.data["observations"]["counts"]["inference_chunks"], 1);
    }

    if let Some(root) = env::var_os("RECALL_EMBED_RACE_ROOT") {
        let root = Path::new(&root);
        let owned_root = root.to_owned();
        index(
            root,
            Arc::new(AfterInference(move |_| {
                fs::write(owned_root.join("inference-ready"), b"ready").unwrap();
                wait_until(|| owned_root.join("resume").exists());
            })),
            0,
        );
        return;
    }

    let dir = tempfile::TempDir::new().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("claude")).unwrap();
    fs::create_dir(root.join("codex")).unwrap();
    write_session(root, "old synthetic question");
    let test = "embedder::tests::overlapping_index_processes_keep_vectors_for_the_replacement_text";
    let mut old = Worker(
        Command::new(env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env("RECALL_EMBED_RACE_ROOT", root)
            .spawn()
            .unwrap(),
    );
    wait_until(|| {
        assert!(
            old.0.try_wait().unwrap().is_none(),
            "old worker exited before inference"
        );
        root.join("inference-ready").exists()
    });
    let conn = open_db(&root.join("race.db")).unwrap();
    let session_chunk = || -> (i64, i64, String) {
        conn.query_row("SELECT id, generation, content FROM qa_chunks", [], |row| {
            row.try_into()
        })
        .unwrap()
    };
    let (id, generation, original) = session_chunk();
    assert_eq!(original, "old synthetic question");
    write_session(root, "new synthetic question");
    index(root, Arc::new(MockEmbedder::new()), 1);
    let (replacement_id, replacement_generation, body) = session_chunk();
    assert_eq!(id, replacement_id, "exercise actual tail-ID reuse");
    assert_ne!(generation, replacement_generation);
    assert_eq!(body, "new synthetic question");
    let saved = saved_vector(&conn, id);
    fs::write(root.join("resume"), b"resume").unwrap();
    wait_until(|| {
        old.0.try_wait().unwrap().is_some_and(|status| {
            assert!(status.success(), "old index worker failed: {status}");
            true
        })
    });
    assert_eq!(
        saved_vector(&conn, id),
        saved,
        "a stale worker must preserve the new vector row and bytes"
    );
    assert_eq!(vec_chunk_count(&conn), 1);
    assert_eq!(pending_count(&conn).unwrap(), 0);
    assert_vectors_match_current_content(&conn);
}

#[test]
fn later_save_failures_return_the_first_error_and_retry_only_rolled_back_batches() {
    let (dir, mut conn) = setup_test_db();
    seed_chunks(&conn, 1281, |id| format!("private input {id:04}"));
    conn.execute_batch(
        "CREATE TEMP TRIGGER reject_save BEFORE UPDATE OF vec_rowid_lo ON qa_chunks
        WHEN NEW.id = 1154 BEGIN SELECT RAISE(ABORT, 'second save'); END;",
    )
    .unwrap();
    let reader = open_db(&dir.path().join("test.db")).unwrap();
    let saved_ids = || {
        reader
            .prepare("SELECT chunk_id FROM vec_chunks ORDER BY chunk_id")
            .unwrap()
            .query_map([], |row| row.get::<_, i64>(0))
            .unwrap()
            .collect::<SqlResult<Vec<_>>>()
            .unwrap()
    };
    let batches = AtomicUsize::new(0);
    let embedder = AfterInference(|vectors| {
        if batches.fetch_add(1, Ordering::SeqCst) == 8 {
            vectors[1] = ChunkedEmbedding::try_new(vec![vec![0.0; 1]]).unwrap();
        }
    });
    let (observer, lines) = recording();
    let commits = Mutex::new(Vec::new());
    let error = observe(
        &mut conn,
        &embedder,
        Some(&|done, total| {
            assert!(
                lines
                    .borrow()
                    .last()
                    .unwrap()
                    .contains("embedding_db_save: committed")
            );
            let mut expected: Vec<i64> = (1..=i64::try_from(done.min(1024)).unwrap()).collect();
            if done == 1025 {
                expected.push(1281);
            }
            assert_eq!(saved_ids(), expected);
            commits.lock().unwrap().push((done, total));
        }),
        &observer,
    )
    .err()
    .expect("the second page must fail to save");
    assert!(
        error.to_string().contains("Dimension mismatch"),
        "must reach the failing vector INSERT: {error}"
    );
    assert_eq!(batches.load(Ordering::SeqCst), 11);
    assert_eq!(
        *commits.lock().unwrap(),
        (1..=8)
            .map(|batch| (batch * 128, 1281))
            .chain([(1025, 1281)])
            .collect::<Vec<_>>()
    );
    assert_eq!(saved_ids(), (1..=1024).chain([1281]).collect::<Vec<_>>());
    assert_settled_counts(&observer, 1025, 0, 0, 256);
    assert_eq!(
        lines
            .borrow()
            .iter()
            .filter(|line| line.contains("embedding_db_save: committed"))
            .count(),
        9
    );
    assert_eq!(
        lines
            .borrow()
            .iter()
            .filter(|line| line.contains("embedding_db_save: failed; batch rolled back"))
            .count(),
        2
    );
    let lines = lines.borrow();
    let initial = lines
        .iter()
        .find(|line| line.starts_with("index: embedding counts: "))
        .unwrap();
    let first_counts = logged_counts(initial);
    assert_eq!(first_counts["chunks_unattempted"], 1281);
    assert_eq!(first_counts["chunks_saved"], 0);

    let remaining = pending_snapshot(&reader).unwrap();
    let mut remaining_ids: Vec<_> = remaining.iter().map(|chunk| chunk.id).collect();
    remaining_ids.sort_unstable();
    assert_eq!(remaining_ids, (1025..=1280).collect::<Vec<_>>());
    conn.execute_batch("DROP TRIGGER reject_save;").unwrap();
    let resumed = Observer::default();
    let result = observe(&mut conn, &MockEmbedder::new(), None, &resumed).unwrap();
    assert_eq!(result.embedded, 256);
    assert_settled_counts(&resumed, 256, 0, 0, 0);
    assert_eq!(saved_ids(), (1..=1281).collect::<Vec<_>>());
    assert_eq!(pending_count(&reader).unwrap(), 0);
    assert_vectors_match_current_content(&reader);
}

#[test]
fn failed_database_save_is_counted_without_claiming_a_commit() {
    let (_dir, mut conn) = setup_test_db();
    seed_chunks(&conn, 1, |_| "private input".to_owned());
    conn.execute_batch("PRAGMA query_only = ON;").unwrap();
    let (observer, lines) = recording();
    assert!(observe(&mut conn, &MockEmbedder::new(), None, &observer).is_err());
    assert_settled_counts(&observer, 0, 0, 0, 1);
    let saves: Vec<_> = stable_lines(&lines.borrow())
        .into_iter()
        .filter(|line| line.contains("embedding_db_save:"))
        .collect();
    assert_eq!(
        saves,
        [
            "index: embedding_db_save: started (not yet complete)",
            "index: embedding_db_save: failed; batch rolled back"
        ]
    );
    conn.execute_batch("PRAGMA query_only = OFF;").unwrap();
    assert_eq!(
        embed_pending(&mut conn, &MockEmbedder::new())
            .unwrap()
            .embedded,
        1
    );
    assert_eq!(pending_count(&conn).unwrap(), 0);
}

const EIGHT_MIB: usize = 8 * 1024 * 1024;

#[test]
fn byte_bounded_pages_preserve_unicode_nuls_and_an_oversized_chunk() {
    let (_dir, mut conn) = setup_test_db();
    seed_session(&conn, "s1");
    seed_chunk(&conn, 1, &"c".repeat(EIGHT_MIB + 1));
    seed_chunk(&conn, 2, &"b".repeat(EIGHT_MIB / 2));
    seed_chunk(&conn, 3, &"a".repeat(EIGHT_MIB / 2 - 3));
    seed_chunk(&conn, 4, "é\0x");
    let observer = Observer::default();
    let pages = Mutex::new(Vec::new());
    let result = observe(
        &mut conn,
        &MockEmbedder::new(),
        Some(&|done, total| {
            let counts = observer.snapshot()["counts"].clone();
            pages.lock().unwrap().push((
                done,
                total,
                counts["pending_body_bytes_peak"].as_u64().unwrap(),
            ));
        }),
        &observer,
    )
    .unwrap();
    assert_eq!(result.embedded, 4);
    assert_eq!(
        *pages.lock().unwrap(),
        vec![(2, 4, 4_194_305), (3, 4, 4_194_305), (4, 4, 8_388_609)]
    );
    assert_eq!(observer.snapshot()["counts"]["pending_pages"], 3);
    assert_eq!(observer.snapshot()["counts"]["inference_batches"], 3);
    assert_eq!(pending_count(&conn).unwrap(), 0);
    assert_vectors_match_current_content(&conn);
}

#[test]
fn later_pages_reject_replaced_and_deleted_generations_without_loading_new_bodies() {
    let (dir, mut conn) = setup_test_db();
    seed_chunks(&conn, 1027, |id| format!("input {id:04}"));
    let mut other = open_db(&dir.path().join("test.db")).unwrap();
    let (observer, lines) = recording();
    let other = Mutex::new(&mut other);
    let result = observe(
        &mut conn,
        &MockEmbedder::new(),
        Some(&|done, total| {
            assert_eq!(total, 1027);
            if done != 128 {
                return;
            }
            let writer = other.lock().unwrap();
            writer
                .execute("DELETE FROM qa_chunks WHERE id IN (1025, 1026, 1027)", [])
                .unwrap();
            seed_chunk(&writer, 1026, &"x".repeat(EIGHT_MIB + 1));
            seed_chunk(&writer, 1027, "input 1027");
            seed_chunk(&writer, 1028, "new input");
            seed_chunk_vector(
                &writer,
                1027,
                0,
                &MockEmbedder::deterministic_vector("input 1027"),
            );
        }),
        &observer,
    )
    .unwrap();
    assert_eq!(result.embedded, 1024);
    let counts = observer.snapshot()["counts"].clone();
    let lines = lines.borrow();
    assert_eq!(logged_counts(lines.last().unwrap()), counts);
    assert_settled_counts(&observer, 1024, 0, 3, 0);
    assert_eq!(counts["inference_chunks"], 1024);
    assert_eq!(counts["pending_body_bytes_peak"], 10_240);
    assert_eq!(pending_count(&conn).unwrap(), 2);
    let resumed = embed_pending(&mut conn, &MockEmbedder::new()).unwrap();
    assert_eq!(resumed.embedded, 2);
    assert_eq!(pending_count(&conn).unwrap(), 0);
    let (rows, distinct): (i64, i64) = conn
        .query_row(
            "SELECT COUNT(*), COUNT(DISTINCT chunk_id) FROM vec_chunks",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!((rows, distinct), (1027, 1027));
    assert_vectors_match_current_content(&conn);
}

#[test]
fn resaving_chunks_replaces_their_vectors_after_checking_every_recorded_range() {
    let (_dir, mut conn) = setup_test_db();
    seed_chunks(&conn, 2, |id| format!("content {id}"));
    let pending = pending_snapshot(&conn).unwrap();
    assert_eq!(pending[0].id, 1);
    embed_pending(&mut conn, &MockEmbedder::with_vectors_per_text(2)).unwrap();
    conn.execute("UPDATE qa_chunks SET content = 'changed' WHERE id = 1", [])
        .unwrap();
    let chunks = load_page(&conn, &pending[..1]).unwrap();
    assert_eq!(chunks[0].content, "changed");
    let vectors = [MockEmbedder::with_vectors_per_text(3)
        .embed_document(&chunks[0].content)
        .unwrap()];
    assert_eq!(save_embeddings(&mut conn, &chunks, &vectors).unwrap(), 1);
    assert_eq!(
        collect_strings(
            &conn,
            "SELECT json_array(rowid, chunk_id, sub_idx) FROM vec_chunks ORDER BY rowid"
        ),
        ["[3,2,0]", "[4,2,1]", "[5,1,0]", "[6,1,1]", "[7,1,2]"]
    );
    assert_eq!(
        collect_strings(
            &conn,
            "SELECT json_array(id, vec_rowid_lo, vec_rowid_hi) FROM qa_chunks ORDER BY id"
        ),
        ["[1,5,7]", "[2,3,4]"]
    );
    assert_eq!(save_embeddings(&mut conn, &chunks, &vectors).unwrap(), 1);
    assert_eq!(vec_chunk_count(&conn), 5);
    assert_eq!(
        collect_strings(
            &conn,
            "SELECT json_array(v.sub_idx, v.rowid - c.vec_rowid_lo, c.vec_rowid_hi - c.vec_rowid_lo) FROM qa_chunks c JOIN vec_chunks v ON c.id = v.chunk_id WHERE c.id = 1 ORDER BY v.sub_idx"
        ),
        ["[0,0,2]", "[1,1,2]", "[2,2,2]"]
    );

    conn.execute("UPDATE qa_chunks SET vec_rowid_hi = x'ff' WHERE id = 2", [])
        .unwrap();
    let chunks = load_page(&conn, &pending).unwrap();
    let wrong_width = ChunkedEmbedding::try_new(vec![vec![0.0]]).unwrap();
    let [valid] = vectors;
    let error = save_embeddings(&mut conn, &chunks, &[wrong_width, valid]).unwrap_err();
    assert!(
        matches!(error.downcast_ref::<rusqlite::Error>(), Some(rusqlite::Error::InvalidColumnType(_, name, Type::Blob)) if name == "vec_rowid_hi"),
        "{error}"
    );
    assert_eq!(vec_chunk_count(&conn), 5);
}

#[test]
fn indexing_stores_each_embedding_component_times_300_rounded_into_int8() {
    let (_dir, mut conn) = setup_test_db();
    seed_chunks(&conn, 1, |_| "rounding".to_owned());
    let pending = pending_snapshot(&conn).unwrap();
    let chunks = load_page(&conn, &pending).unwrap();
    let mut vector = vec![0.0; EMBEDDING_DIMS];
    vector[..11].copy_from_slice(&[
        0.1,
        -0.2,
        0.375,
        -0.375,
        127.0 / 300.0,
        0.43,
        -0.43,
        1.0,
        -1.0,
        0.0001,
        f32::NAN,
    ]);
    let embeddings = [ChunkedEmbedding::try_new(vec![vector]).unwrap()];
    assert_eq!(save_embeddings(&mut conn, &chunks, &embeddings).unwrap(), 1);

    let stored: Vec<u8> = conn
        .query_row(
            "SELECT embedding FROM vec_chunks WHERE chunk_id = 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let mut expected = vec![0i8; EMBEDDING_DIMS];
    expected[..11].copy_from_slice(&[30, -60, 113, -113, 127, 127, -127, 127, -127, 0, 0]);
    assert_eq!(stored, bytemuck::cast_slice::<i8, u8>(&expected));
}

#[test]
fn identical_text_is_inferred_once_and_saved_for_every_chunk() {
    let (_dir, mut conn) = setup_test_db();
    seed_chunks(&conn, 4, |id| {
        if id % 2 == 0 { "abc" } else { "ABC" }.to_owned()
    });
    let model = MockEmbedder::with_vectors_per_text(2);
    let result = embed_pending(&mut conn, &model).unwrap();
    assert_eq!(model.calls(), 2);
    assert_eq!(result.embedded, 4);
    assert_eq!(vec_chunk_count(&conn), 8);
    let mut stmt = conn
        .prepare(
            "SELECT v.embedding, c.content, v.sub_idx FROM vec_chunks v
         JOIN qa_chunks c ON c.id = v.chunk_id AND v.rowid BETWEEN c.vec_rowid_lo AND c.vec_rowid_hi
         ORDER BY c.id, v.sub_idx",
        )
        .unwrap();
    let rows = stmt
        .query_map([], |row| row.try_into())
        .unwrap()
        .collect::<SqlResult<Vec<(Vec<u8>, String, i64)>>>()
        .unwrap();
    assert_eq!(rows.len(), 8);
    for (bytes, text, sub_idx) in rows {
        let window = if sub_idx == 0 {
            text
        } else {
            format!("{text}#{sub_idx}")
        };
        assert_eq!(
            bytes,
            quantize_int8(&MockEmbedder::deterministic_vector(&window))
        );
    }
}
