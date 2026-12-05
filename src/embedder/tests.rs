use crate::test_support::QUANTIZATION_CASES;
#[path = "../../tests/support/child.rs"]
mod child;
mod embedded_states;

use crate::test_support::TestSql as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::db::{open_db, read_tuples, setup_test_db};
use crate::embedding::{EMBEDDING_DIMS, EmbedError};
use crate::index_observer::{recording, recording_with, stable_lines};
use crate::test_support::read_column;
use crate::test_support::seed_text_vector;
use rusqlite::types::Type;
use std::{cell::RefCell, rc::Rc};

pub(crate) fn embed_pending(conn: &mut Connection, embedder: &dyn Embed) -> Result<EmbedResult> {
    observe(conn, embedder, &Observer::default())
}

fn observe(
    conn: &mut Connection,
    embedder: &dyn Embed,
    observer: &Observer,
) -> Result<EmbedResult> {
    embed_pending_observed(conn, embedder, &EmbedOptions::default(), observer)
}

fn recording_commits(
    check: impl FnMut(&Observer, usize, usize) + 'static,
) -> (Observer, Rc<RefCell<Vec<String>>>) {
    let check = RefCell::new(check);
    recording_with(move |observer, line| {
        if line.starts_with("index: embedding_db_save: committed (") {
            (check.borrow_mut())(
                observer,
                observer.recorded_count("chunks_saved"),
                observer.recorded_count("chunks_pending_snapshot"),
            );
        }
    })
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

#[track_caller]
fn assert_single_window_run(conn: &Connection, result: &EmbedResult, saved: usize, failed: usize) {
    assert_eq!((result.embedded, result.failed_count), (saved, failed));
    conn.assert_count("vec_chunks", saved as i64);
    assert_eq!(pending_count(conn).unwrap(), failed);
}

fn matching_lines(lines: &[String], text: &str) -> usize {
    lines.iter().filter(|line| line.contains(text)).count()
}

fn logged_counts(line: &str) -> serde_json::Value {
    serde_json::from_str(
        line.strip_prefix("index: embedding counts: ")
            .expect("embedding counts event"),
    )
    .unwrap()
}

#[derive(Debug)]
pub(crate) struct MockEmbedder<F = fn(&mut Vec<ChunkedEmbedding>)> {
    after_inference: F,
    call_count: AtomicUsize,
    fail_after: Option<usize>,
    max_batch: usize,
    fail_on_texts: Vec<&'static str>,
    captured_options: Mutex<Vec<EmbedOptions>>,
    vectors_per_text: usize,
}

impl MockEmbedder {
    pub(crate) fn new() -> Self {
        Self::after_inference(|_| {})
    }

    fn after_inference<F: Fn(&mut Vec<ChunkedEmbedding>)>(hook: F) -> MockEmbedder<F> {
        MockEmbedder {
            after_inference: hook,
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

    pub(crate) fn failing_on<const N: usize>(texts: [&'static str; N]) -> Self {
        Self {
            fail_on_texts: texts.into(),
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

impl<F: Fn(&mut Vec<ChunkedEmbedding>) + Send + Sync> Embed for MockEmbedder<F> {
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let count = self.call_count.fetch_add(1, Ordering::SeqCst);
        if self.fail_after.is_some_and(|limit| count >= limit) {
            return Err(anyhow::anyhow!("mock failure").into());
        }
        Ok(MockEmbedder::deterministic_vector(text))
    }

    fn embed_document(&self, text: &str) -> Result<ChunkedEmbedding, EmbedError> {
        let mut chunks = vec![self.embed_query(text)?];
        if self.vectors_per_text == 0 {
            return Err(EmbedError::EmptySequence);
        }
        chunks.extend(
            (1..self.vectors_per_text)
                .map(|i| MockEmbedder::deterministic_vector(&format!("{text}#{i}"))),
        );
        ChunkedEmbedding::try_new(chunks)
    }

    fn embed_documents_batch(
        &self,
        texts: &[&str],
        options: &EmbedOptions,
    ) -> Result<Vec<ChunkedEmbedding>, EmbedError> {
        self.captured_options.lock().unwrap().push(*options);
        if texts.len() > self.max_batch {
            return Err(anyhow::anyhow!("batch too large").into());
        }
        if let Some(poison) = self
            .fail_on_texts
            .iter()
            .find(|poison| texts.contains(poison))
        {
            return Err(anyhow::anyhow!("poison text: {poison}").into());
        }
        let mut vectors = texts
            .iter()
            .map(|t| self.embed_document(t))
            .collect::<Result<_, _>>()?;
        (self.after_inference)(&mut vectors);
        Ok(vectors)
    }
}

fn pending_index(
    contents: impl IntoIterator<Item = impl AsRef<str>>,
) -> (tempfile::TempDir, Connection) {
    let (dir, mut conn) = setup_test_db();
    let tx = conn.transaction().unwrap();
    tx.seed_pending_chunks(contents);
    tx.commit().unwrap();
    (dir, conn)
}

#[test]
fn successful_batches_survive_a_poison_batch_and_failed_chunks_retry() {
    let (_dir, mut conn) = pending_index((1..=1024).map(|id| format!("content_{id:04}")));
    conn.seed_chunk(1025, "x");

    let poisoned = MockEmbedder::failing_on(["x"]);
    let (observer, lines) = recording();
    let first = observe(&mut conn, &poisoned, &observer).unwrap();
    let counts = observer.snapshot()["counts"].clone();
    assert_settled_counts(&observer, 1024, 1, 0, 0);
    let events = lines.borrow();
    assert_eq!(matching_lines(&events, "poison text"), 0);
    assert_eq!(matching_lines(&events, "embedding_db_save: committed"), 15);
    drop(events);
    assert_single_window_run(&conn, &first, 1024, 1);

    assert_eq!(counts["pending_pages"], 2);
    assert_eq!(counts["inference_chunks"], 1279);
    assert_eq!(counts["inference_batches"], 23);
    assert_eq!(
        assert_resume(&mut conn, 1, &observer),
        (1..=1025).collect::<Vec<_>>()
    );
}

#[test]
fn batch_splitting_stops_after_two_failures_and_retries_only_the_failing_half() {
    for (size, broken, batches, failed) in [
        (1, MockEmbedder::failing_after(0), 1, 1),
        (5, MockEmbedder::failing_on(["content_0001"]), 5, 1),
        (5, MockEmbedder::failing_on(["content_0005"]), 7, 1),
        (128, MockEmbedder::failing_after(0), 3, 128),
        (
            128,
            MockEmbedder::failing_on(["content_0001", "content_0128"]),
            3,
            128,
        ),
        (128, MockEmbedder::failing_on(["content_0128"]), 15, 1),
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
        let (_dir, mut conn) = pending_index((1..=size).map(|id| format!("content_{id:04}")));
        let observer = Observer::with_reporter(move |observer, line| {
            let inference = line.starts_with("index: inference:");
            if inference || line.contains("embedding_db_save: started") {
                let first = inference && observer.recorded_count("inference_batches") == 1;
                let expected = if first { size } else { 0 };
                assert_eq!(
                    observer.recorded_count("chunks_unattempted"),
                    expected,
                    "{line}"
                );
            }
        });
        let result = observe(&mut conn, &broken, &observer).unwrap();
        assert_eq!(observer.snapshot()["counts"]["inference_batches"], batches);
        assert_single_window_run(&conn, &result, size - failed, failed);
        assert_settled_counts(&observer, size - failed, failed, 0, 0);
    }
}

#[test]
fn wrong_document_count_leaves_every_chunk_pending() {
    for bodies in [["document 1", "document 2"], ["same", "same"]] {
        for extra in [false, true] {
            let (_dir, mut conn) = pending_index(bodies);
            let model = MockEmbedder::after_inference(|vectors| {
                if extra {
                    vectors
                        .push(ChunkedEmbedding::try_new(vec![vec![1.0; EMBEDDING_DIMS]]).unwrap());
                } else {
                    vectors.pop();
                }
            });
            let result = embed_pending(&mut conn, &model).unwrap();
            assert_single_window_run(&conn, &result, 0, 2);
        }
    }
}

fn saved_vector(conn: &Connection, id: i64) -> (i64, Vec<u8>) {
    conn.query_row(
        "SELECT rowid, embedding FROM vec_chunks WHERE chunk_id = ?1",
        [id],
        |row| row.try_into(),
    )
    .unwrap()
}

fn pending_ids(conn: &Connection) -> Vec<i64> {
    let mut ids: Vec<_> = pending_snapshot(conn)
        .unwrap()
        .into_iter()
        .map(|c| c.id)
        .collect();
    ids.sort_unstable();
    ids
}

fn assert_stored_windows(conn: &Connection, windows: i64) -> Vec<i64> {
    let rows: Vec<(i64, i64, String, Vec<u8>)> = read_tuples(conn, "SELECT v.chunk_id, v.sub_idx, c.content, v.embedding FROM vec_chunks v
         LEFT JOIN qa_chunks c ON c.id = v.chunk_id AND v.rowid BETWEEN c.vec_rowid_lo AND c.vec_rowid_hi
         ORDER BY v.chunk_id, v.sub_idx").unwrap();
    let mut owners = Vec::new();
    for group in rows.chunk_by(|left, right| left.0 == right.0) {
        assert_eq!(group.len() as i64, windows);
        owners.push(group[0].0);
        for (expected, (_, sub_idx, text, bytes)) in (0..).zip(group) {
            assert_eq!(*sub_idx, expected);
            let window = if expected == 0 {
                text.clone()
            } else {
                format!("{text}#{expected}")
            };
            assert_eq!(
                *bytes,
                quantize_int8(MockEmbedder::deterministic_vector(&window))
            );
        }
    }
    owners
}

pub(crate) fn assert_resume(
    conn: &mut Connection,
    expected: usize,
    observer: &Observer,
) -> Vec<i64> {
    assert_eq!(pending_count(conn).unwrap(), expected);
    let result = observe(conn, &MockEmbedder::new(), observer).unwrap();
    assert_eq!((result.embedded, result.failed_count), (expected, 0));
    assert_settled_counts(observer, expected, 0, 0, 0);
    assert_eq!(observer.recorded_count("inference_chunks"), expected);
    assert_eq!(pending_count(conn).unwrap(), 0);
    assert_stored_windows(conn, 1)
}

#[test]
fn interrupted_inference_replaces_vectors_only_for_the_same_content_and_generation() {
    let (dir, mut conn) = pending_index([
        "unchanged input that sorts last",
        "old 2",
        "old 3",
        "old 4",
        "old 5",
        "old 6",
        "old 7",
    ]);
    let other_saved = Mutex::new(None);
    let embedder = MockEmbedder::after_inference(|_| {
        let mut other = open_db(&dir.path().join("test.db")).unwrap();
        let tx = other.transaction().unwrap();
        tx.batch(
            "UPDATE qa_chunks SET content = 'temporary content' WHERE id = 6;
             UPDATE qa_chunks SET content = 'old 6' WHERE id = 6;
             UPDATE qa_chunks SET content = 'updated content' WHERE id = 2;
             DELETE FROM qa_chunks WHERE id IN (3, 4, 5, 7);
             INSERT INTO qa_chunks (id, session_id, content) VALUES
                (4, 's1', 'replacement content'), (5, 's1', 'old 5'),
                (7, 's1', 'another worker saved this');",
        );
        tx.commit().unwrap();
        seed_text_vector(&other, 6, "distinguishable vector from the other worker");
        seed_text_vector(&other, 7, "another worker saved this");
        *other_saved.lock().unwrap() = Some([6, 7].map(|id| saved_vector(&other, id)));
    });
    let (observer, lines) = recording_commits(|_, done, total| assert_eq!((done, total), (2, 7)));
    let result = observe(&mut conn, &embedder, &observer).unwrap();
    assert_eq!((result.embedded, result.failed_count), (2, 0));
    assert_eq!(
        matching_lines(&lines.borrow(), "embedding_db_save: committed"),
        1
    );
    assert_settled_counts(&observer, 2, 0, 5, 0);
    let [same_generation, new_generation] = other_saved.into_inner().unwrap().unwrap();
    assert_ne!(saved_vector(&conn, 6).1, same_generation.1);
    assert_eq!(saved_vector(&conn, 7), new_generation);
    assert_stored_windows(&conn, 1);
    assert_eq!(pending_ids(&conn), [2, 4, 5]);
    assert_resume(&mut conn, 3, &Observer::default());
}

#[test]
fn overlapping_index_processes_keep_vectors_for_the_replacement_text() {
    use crate::test_support::{test_process, wait_for};
    use std::env;
    use std::fs;
    use std::path::Path;
    use std::sync::Arc;

    use crate::commands::index::index_and_report_observed;
    use crate::indexer::IndexOptions;

    fn write_session(root: &Path, text: &str) {
        fs::write(root.join("claude/session.jsonl"), format!(
            "{{\"type\":\"user\",\"cwd\":\"/synthetic\",\"message\":{{\"role\":\"user\",\"content\":\"{text}\"}},\"timestamp\":\"2026-09-20T00:00:00Z\"}}\n"
        )).unwrap();
    }

    fn index(root: &Path, embedder: Arc<dyn Embed>, expected_embedded: usize) {
        let result = index_and_report_observed(
            &Some(root.join("race.db")),
            &IndexOptions::for_roots(&root.join("claude"), &root.join("codex"), true),
            || Ok(embedder),
            EmbedOptions::default(),
            Observer::stderr(),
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
            Arc::new(MockEmbedder::after_inference(move |_| {
                fs::write(owned_root.join("inference-ready"), b"ready").unwrap();
                wait_for(30, || owned_root.join("resume").exists().then_some(()));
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
    let mut old = child::spawn(
        test_process(
            "embedder::tests::overlapping_index_processes_keep_vectors_for_the_replacement_text",
        )
        .env("RECALL_EMBED_RACE_ROOT", root),
    );
    wait_for(30, || {
        assert!(
            old.try_wait().unwrap().is_none(),
            "old worker exited before inference"
        );
        root.join("inference-ready").exists().then_some(())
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
    let status = wait_for(30, || old.try_wait().unwrap());
    assert!(status.success(), "old index worker failed: {status}");
    assert_eq!(
        saved_vector(&conn, id),
        saved,
        "a stale worker must preserve the new vector row and bytes"
    );
    conn.assert_count("vec_chunks", 1);
    assert_eq!(pending_count(&conn).unwrap(), 0);
    assert_stored_windows(&conn, 1);
}

#[test]
fn later_save_failures_return_the_first_error_and_retry_only_rolled_back_batches() {
    let (dir, mut conn) = pending_index((1..=1281).map(|id| format!("private input {id:04}")));
    conn.batch(
        "CREATE TEMP TRIGGER reject_save BEFORE UPDATE OF vec_rowid_lo ON qa_chunks
        WHEN NEW.id = 1154 BEGIN SELECT RAISE(ABORT, 'second save'); END;",
    );
    let reader = Rc::new(open_db(&dir.path().join("test.db")).unwrap());
    let saved_ids = |conn: &Connection| -> Vec<i64> {
        read_column(
            conn,
            "SELECT chunk_id FROM vec_chunks ORDER BY chunk_id",
            [],
        )
        .unwrap()
    };
    let batches = AtomicUsize::new(0);
    let embedder = MockEmbedder::after_inference(|vectors| {
        if batches.fetch_add(1, Ordering::SeqCst) == 8 {
            vectors[1] = ChunkedEmbedding::try_new(vec![vec![0.0; 1]]).unwrap();
        }
    });
    let committed_reader = Rc::clone(&reader);
    let mut expected_commits = (128..=1024).step_by(128).chain([1025]);
    let (observer, lines) = recording_commits(move |_, done, total| {
        assert_eq!((Some(done), total), (expected_commits.next(), 1281));
        let mut expected: Vec<i64> = (1..=i64::try_from(done.min(1024)).unwrap()).collect();
        if done == 1025 {
            expected.push(1281);
        }
        assert_eq!(saved_ids(&committed_reader), expected);
    });
    let error = observe(&mut conn, &embedder, &observer)
        .err()
        .expect("the second page must fail to save");
    assert!(
        error.to_string().contains("Dimension mismatch"),
        "must reach the failing vector INSERT: {error}"
    );
    assert_eq!(batches.load(Ordering::SeqCst), 11);
    assert_eq!(
        saved_ids(&reader),
        (1..=1024).chain([1281]).collect::<Vec<_>>()
    );
    assert_settled_counts(&observer, 1025, 0, 0, 256);
    let lines = lines.borrow();
    assert_eq!(matching_lines(&lines, "embedding_db_save: committed"), 9);
    assert_eq!(
        matching_lines(&lines, "embedding_db_save: failed; batch rolled back"),
        2
    );
    let initial = lines
        .iter()
        .find(|line| line.starts_with("index: embedding counts: "))
        .unwrap();
    let first_counts = logged_counts(initial);
    assert_eq!(first_counts["chunks_unattempted"], 1281);
    assert_eq!(first_counts["chunks_saved"], 0);

    assert_eq!(pending_ids(&reader), (1025..=1280).collect::<Vec<_>>());
    conn.batch("DROP TRIGGER reject_save;");
    assert_resume(&mut conn, 256, &Observer::default());
    assert_eq!(saved_ids(&reader), (1..=1281).collect::<Vec<_>>());
    assert_eq!(pending_count(&reader).unwrap(), 0);
}

#[test]
fn a_rolled_back_half_stays_pending_while_the_other_half_retries_inference() {
    let (_dir, mut conn) = pending_index(["a", "b", "c", "d"]);
    conn.batch(
        "CREATE TEMP TRIGGER reject_b BEFORE UPDATE OF vec_rowid_lo ON qa_chunks
         WHEN NEW.content = 'b' BEGIN SELECT RAISE(ABORT, 'cannot save b'); END;",
    );
    let (observer, _) = recording();
    let error = observe(&mut conn, &MockEmbedder::failing_on(["d"]), &observer)
        .err()
        .expect("the save error must reach the caller");
    assert!(error.to_string().contains("cannot save b"));
    assert_eq!(observer.recorded_count("inference_batches"), 5);
    assert_settled_counts(&observer, 1, 1, 0, 2);
    assert_eq!(pending_ids(&conn), [1, 2, 4]);
}

#[test]
fn failed_database_save_is_counted_without_claiming_a_commit() {
    let (_dir, mut conn) = pending_index((1..=4).map(|id| format!("private input {id}")));
    conn.batch("PRAGMA query_only = ON;");
    let (observer, lines) = recording();
    let model = MockEmbedder {
        max_batch: 2,
        ..MockEmbedder::new()
    };
    assert!(observe(&mut conn, &model, &observer).is_err());
    assert_settled_counts(&observer, 0, 0, 0, 4);
    assert_eq!(observer.snapshot()["counts"]["inference_batches"], 3);
    let lines = lines.borrow();
    let saves: Vec<_> = stable_lines(&lines)
        .into_iter()
        .filter(|line| line.contains("embedding_db_save:"))
        .collect();
    let rolled_back = [
        "index: embedding_db_save: started (not yet complete)",
        "index: embedding_db_save: failed; batch rolled back",
    ];
    assert_eq!(saves, rolled_back.repeat(2));
    conn.batch("PRAGMA query_only = OFF;");
    assert_eq!(embed_pending(&mut conn, &model).unwrap().embedded, 4);
    assert_eq!(pending_count(&conn).unwrap(), 0);
}

const EIGHT_MIB: usize = 8 * 1024 * 1024;

#[test]
fn byte_bounded_pages_preserve_unicode_nuls_and_an_oversized_chunk() {
    let (_dir, mut conn) = pending_index([
        "c".repeat(EIGHT_MIB + 1),
        "b".repeat(EIGHT_MIB / 2),
        "a".repeat(EIGHT_MIB / 2 - 3),
        "é\0x".into(),
    ]);
    let mut pages = [(2, 4, 4_194_305), (3, 4, 4_194_305), (4, 4, 8_388_609)].into_iter();
    let (observer, lines) = recording_commits(move |observer, done, total| {
        let peak = observer.recorded_count("pending_body_bytes_peak");
        assert_eq!(Some((done, total, peak)), pages.next());
    });
    let result = observe(&mut conn, &MockEmbedder::new(), &observer).unwrap();
    assert_single_window_run(&conn, &result, 4, 0);
    assert_eq!(
        matching_lines(&lines.borrow(), "embedding_db_save: committed"),
        3
    );
    assert_eq!(observer.snapshot()["counts"]["pending_pages"], 3);
    assert_eq!(observer.snapshot()["counts"]["inference_batches"], 3);
    assert_stored_windows(&conn, 1);
}

#[test]
fn later_pages_reject_replaced_and_deleted_generations_without_loading_new_bodies() {
    let (dir, mut conn) = pending_index((1..=1027).map(|id| format!("input {id:04}")));
    let writer = open_db(&dir.path().join("test.db")).unwrap();
    let (observer, lines) = recording_commits(move |_, done, total| {
        assert_eq!(total, 1027);
        if done != 128 {
            return;
        }
        writer.batch("DELETE FROM qa_chunks WHERE id IN (1025, 1026, 1027)");
        writer.seed_chunk(1026, &"x".repeat(EIGHT_MIB + 1));
        writer.seed_chunk(1027, "input 1027");
        writer.seed_chunk(1028, "new input");
        seed_text_vector(&writer, 1027, "input 1027");
    });
    let result = observe(&mut conn, &MockEmbedder::new(), &observer).unwrap();
    assert_eq!(result.embedded, 1024);
    let counts = observer.snapshot()["counts"].clone();
    let lines = lines.borrow();
    assert_eq!(logged_counts(lines.last().unwrap()), counts);
    assert_settled_counts(&observer, 1024, 0, 3, 0);
    assert_eq!(counts["inference_chunks"], 1024);
    assert_eq!(counts["pending_body_bytes_peak"], 10_240);
    assert_eq!(
        assert_resume(&mut conn, 2, &Observer::default()),
        (1..=1024).chain(1026..=1028).collect::<Vec<_>>()
    );
}

#[test]
fn resaving_chunks_replaces_their_vectors_after_checking_every_recorded_range() {
    let (_dir, mut conn) = pending_index((1..=2).map(|id| format!("content {id}")));
    let pending = pending_snapshot(&conn).unwrap();
    assert_eq!(pending[0].id, 1);
    embed_pending(&mut conn, &MockEmbedder::with_vectors_per_text(2)).unwrap();
    conn.batch("UPDATE qa_chunks SET content = 'changed' WHERE id = 1");
    let chunks = load_page(&conn, &pending[..1]).unwrap();
    assert_eq!(chunks[0].content, "changed");
    let (mut vector, mut expected): (Vec<_>, Vec<_>) = QUANTIZATION_CASES
        .into_iter()
        .flat_map(|(inputs, levels)| inputs.into_iter().zip(levels))
        .unzip();
    vector.resize(EMBEDDING_DIMS, 0.0);
    expected.resize(EMBEDDING_DIMS, 0);
    let vectors = [ChunkedEmbedding::try_new(vec![
        vec![0.0; EMBEDDING_DIMS],
        vector,
        vec![0.0; EMBEDDING_DIMS],
    ])
    .unwrap()];
    assert_eq!(save_embeddings(&mut conn, &chunks, &vectors).unwrap(), 1);
    let stored: Vec<u8> = conn.scalar(
        "SELECT embedding FROM vec_chunks WHERE chunk_id = 1 AND sub_idx = 1",
        [],
    );
    assert_eq!(stored, bytemuck::cast_slice::<i8, u8>(&expected));
    conn.assert_strings(
        "SELECT json_array(rowid, chunk_id, sub_idx) FROM vec_chunks ORDER BY rowid",
        &["[3,2,0]", "[4,2,1]", "[5,1,0]", "[6,1,1]", "[7,1,2]"],
    );
    conn.assert_strings(
        "SELECT json_array(id, vec_rowid_lo, vec_rowid_hi) FROM qa_chunks ORDER BY id",
        &["[1,5,7]", "[2,3,4]"],
    );
    assert_eq!(save_embeddings(&mut conn, &chunks, &vectors).unwrap(), 1);
    conn.assert_count("vec_chunks", 5);
    conn.assert_strings("SELECT json_array(v.sub_idx, v.rowid - c.vec_rowid_lo, c.vec_rowid_hi - c.vec_rowid_lo) FROM qa_chunks c JOIN vec_chunks v ON c.id = v.chunk_id WHERE c.id = 1 ORDER BY v.sub_idx",
        &["[0,0,2]", "[1,1,2]", "[2,2,2]"],
    );

    conn.run(
        "UPDATE qa_chunks SET content = ?",
        ["x".repeat(EIGHT_MIB / 2 + 1)],
    );
    conn.batch("UPDATE qa_chunks SET vec_rowid_hi = x'ff' WHERE id = 2");
    let (page, rest) = split_batch(&pending, PENDING_PAGE_CHUNKS, |chunk| chunk.bytes);
    assert!(rest.is_empty());
    let chunks = load_page(&conn, page).unwrap();
    assert_eq!(
        chunks.iter().map(|c| c.content.len()).sum::<usize>(),
        EIGHT_MIB + 2
    );
    let wrong_width = ChunkedEmbedding::try_new(vec![vec![0.0]]).unwrap();
    let [valid] = vectors;
    let error = save_embeddings(&mut conn, &chunks, &[wrong_width, valid]).unwrap_err();
    assert!(
        matches!(error.downcast_ref::<rusqlite::Error>(), Some(rusqlite::Error::InvalidColumnType(_, name, Type::Blob)) if name == "vec_rowid_hi"),
        "{error}"
    );
    conn.assert_count("vec_chunks", 5);
}

#[test]
fn pending_chunks_are_read_through_their_own_index_and_never_through_the_vector_table() {
    let (_dir, conn) = setup_test_db();
    for sql in [PENDING_COUNT, PENDING_IDENTITIES] {
        let plan = conn.query_plan(sql, []);
        assert!(
            plan.iter()
                .all(|step| step.contains("idx_qa_chunks_pending")),
            "{sql}: {plan:?}"
        );
    }
}

#[test]
fn vectors_that_do_not_receive_consecutive_rowids_roll_back_their_batch() {
    let (_dir, mut conn) = pending_index(["two windows"]);
    conn.batch(
        "CREATE TEMP TABLE vec_chunks (embedding, chunk_id, sub_idx);
         INSERT INTO vec_chunks (rowid, chunk_id) VALUES (9223372036854775807, 99);",
    );
    let pending = pending_snapshot(&conn).unwrap();
    let chunks = load_page(&conn, &pending).unwrap();
    let two_windows = [ChunkedEmbedding::try_new(vec![vec![0.0; EMBEDDING_DIMS]; 2]).unwrap()];
    let error = save_embeddings(&mut conn, &chunks, &two_windows).unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("embedding 1 of chunk 1 received rowid "),
        "{error}"
    );
    conn.assert_count("temp.vec_chunks", 1);
    conn.assert_count("qa_chunks WHERE vec_rowid_lo IS NOT NULL", 0);
}

#[test]
fn identical_text_is_inferred_once_and_saved_for_every_chunk() {
    let (_dir, mut conn) = pending_index(["!!z", "z!!", "!!z", "z!!"]);
    let model = MockEmbedder::with_vectors_per_text(2);
    let result = embed_pending(&mut conn, &model).unwrap();
    assert_eq!(model.calls(), 2);
    assert_eq!(result.embedded, 4);
    assert_eq!(assert_stored_windows(&conn, 2), [1, 2, 3, 4]);
}
