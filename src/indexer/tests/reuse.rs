use super::*;
use crate::embedder::assert_resume;
use crate::search::{SearchOptions, search};
use crate::test_support::read_column;

const DUPLICATE: &str = "duplicate\nsame answer";
const TAIL: &str = "tail question\ntail answer";
const ORIGINAL: [&str; 3] = [DUPLICATE, DUPLICATE, TAIL];

fn expected_ranges(turns: &[&str], mut rows: impl Iterator<Item = usize>) -> Vec<String> {
    turns
        .iter()
        .map(|turn| {
            let first = rows.next().unwrap();
            let last = rows
                .by_ref()
                .take(turn.matches('\n').count())
                .last()
                .unwrap_or(first);
            serde_json::json!([turn, first, last]).to_string()
        })
        .collect()
}

fn indexed_reuse_log() -> (SessionLogs, Connection) {
    let (log, mut conn) = SessionLogs::with_index("claude", "reuse.jsonl");
    write_conversation(&log.file, &ORIGINAL);
    assert_eq!(log.opts(false).scan(&mut conn, true).indexed, 1);
    (log, conn)
}

fn embedded_reuse_conversation() -> (SessionLogs, Connection) {
    let (log, mut conn) = indexed_reuse_log();
    assert_eq!(index_chunks(&mut conn).unwrap().chunks_created, 3);
    assert_eq!(embed_test_chunks(&mut conn), 3);
    conn.seed_message("other", "user", "unrelated");
    (log, conn)
}

fn rewrite_reuse_conversation(path: &Path, turns: &[&str]) {
    rewrite_with_mtime(
        path,
        conversation(turns),
        SystemTime::now() + Duration::from_secs(10),
    );
}

fn assert_chunk_update(
    conn: &mut Connection,
    opts: &IndexOptions,
    reused: Option<&[String]>,
    turns: &[&str],
) {
    let survivors = reused.unwrap_or_default();
    let mut expected = vec![("files_updated", 1)];
    let total = turns.len() as u64;
    if reused.is_some() {
        let kept = survivors.len() as u64;
        expected.extend([
            ("chunks_matched_committed", kept),
            ("embeddings_reused_committed", kept),
            ("chunks_reconciled_created_committed", total - kept),
            ("chunks_removed_committed", ORIGINAL.len() as u64 - kept),
        ]);
    } else {
        expected.extend([
            ("sessions_chunk_pending", 1),
            ("chunks_created_committed", total),
        ]);
    }
    opts.assert_scan_counts(conn, true, &expected);
    assert_eq!(conn.strings(VECTOR_IDENTITIES), survivors);
    let retained = reused.is_some() && conversation(turns).starts_with(&conversation(&ORIGINAL));
    let ids = (1..=6).filter(|_| retained).chain(8..);
    assert_eq!(conn.strings(CHUNK_RANGES), expected_ranges(turns, ids));
    let pending = turns.len() - survivors.len();
    assert_resume(conn, pending, &Observer::default());
}

fn assert_vectors_match_a_rebuild(conn: &mut Connection, log: &SessionLogs) {
    let kept = conn.strings(VECTOR_CONTENTS);
    log.opts(true).scan_and_chunk(conn, true);
    embed_test_chunks(conn);
    assert_eq!(
        conn.strings(VECTOR_CONTENTS),
        kept,
        "a fresh rebuild stores the same chunks and vectors"
    );
}

#[test]
fn edits_reuse_matching_vectors_only_under_current_rules_and_recompute_message_ranges() {
    let extended = "tail question\ntail answer\ncontinuation needle";
    for (turns, retained, discard_first_vector) in [
        (&ORIGINAL[..], 0..3, false),
        (
            &[
                DUPLICATE,
                DUPLICATE,
                TAIL,
                "appended question\nappended answer",
            ],
            0..3,
            false,
        ),
        (&[DUPLICATE, DUPLICATE, extended], 0..2, false),
        (&[DUPLICATE], 0..1, false),
        (&[DUPLICATE], 0..1, true),
        (&[TAIL, "replacement needle"], 2..3, false),
        (&[TAIL, DUPLICATE, DUPLICATE], 0..3, false),
    ] {
        for (force, obsolete) in [(false, false), (false, true), (true, false), (true, true)] {
            let (log, mut conn) = embedded_reuse_conversation();
            if discard_first_vector {
                conn.batch(
                    "DELETE FROM vec_chunks WHERE rowid = (SELECT min(id) FROM qa_chunks);
                    UPDATE qa_chunks SET embedded = 0 WHERE id = (SELECT min(id) FROM qa_chunks);",
                );
            }
            let before = conn.strings(VECTOR_IDENTITIES);
            assert_eq!(
                before.len(),
                ORIGINAL.len() - usize::from(discard_first_vector)
            );
            if obsolete {
                conn.batch("UPDATE sessions SET chunks_indexed = 99");
            }
            conn.batch("UPDATE qa_chunks SET timestamp = 123");
            let reuse = !force && !obsolete;
            if reuse || turns != ORIGINAL {
                rewrite_reuse_conversation(&log.file, turns);
            }
            let survivors = reuse.then(|| &before[retained.clone()]);
            assert_chunk_update(&mut conn, &log.opts(force), survivors, turns);
            conn.assert_count("qa_chunks WHERE timestamp IS NOT NULL", 0);
            if turns == [TAIL, DUPLICATE, DUPLICATE] {
                let ids: Vec<i64> =
                    read_column(&conn, "SELECT id FROM qa_chunks ORDER BY src_rowid_lo", [])
                        .unwrap();
                assert_eq!(ids, if reuse { [3, 1, 2] } else { [1, 2, 3] });
            }
            if turns.contains(&extended) {
                let results = search(&conn, "continuation", &SearchOptions::default()).unwrap();
                assert_eq!(results.len(), 1);
                assert_eq!(results[0].excerpt, extended);
                let id = conn.scalar("SELECT id FROM qa_chunks WHERE content = ?", [extended]);
                assert_eq!(results[0].chunk_id, Some(id));
            }
            assert_vectors_match_a_rebuild(&mut conn, &log);
        }
    }
}

#[test]
fn interrupted_chunking_resumes_without_parsing_an_unchanged_log_again() {
    let (log, mut conn) = indexed_reuse_log();
    conn.batch("CREATE TEMP TRIGGER fail_chunks BEFORE INSERT ON qa_chunks BEGIN SELECT RAISE(ABORT, 'pause'); END");
    assert_eq!(index_chunks(&mut conn).unwrap_err().to_string(), "pause");
    drop(conn);
    let mut conn = log.open_index();
    assert_eq!(log.opts(false).scan(&mut conn, true).indexed, 0);
    assert_chunk_pass(&mut conn, 1, 0, 3);
    assert_eq!(conn.strings(CHUNK_CONTENT), ORIGINAL);
    assert_resume(&mut conn, 3, &Observer::default());
    assert_vectors_match_a_rebuild(&mut conn, &log);
}

#[test]
fn the_parser_version_before_offline_chunking_decides_whether_vectors_can_be_reused() {
    for marker in [None, Some(-99), Some(-2)] {
        let (log, mut conn) = indexed_reuse_log();
        let opts = log.opts(false);
        let current = marker == Some(-2);
        if !current {
            conn.run("UPDATE sessions SET chunks_indexed = ?", [marker]);
            conn.batch("UPDATE messages SET text = 'obsolete parser output'");
        }
        conn.seed_message("other", "user", "unrelated");
        let mtime = fs::metadata(&log.file).unwrap().modified().unwrap();
        let offline = log.tmp.path().join("offline");
        fs::rename(&log.claude, &offline).unwrap();
        let mut resumed = log.open_index();
        let missing = opts.scan(&mut resumed, true);
        missing.assert_sessions(0, 0, 1);
        missing.assert_skipped(&[(Source::Claude, SkippedReason::AllRootsMissing, 1)]);
        assert_eq!(index_chunks(&mut resumed).unwrap().chunks_created, 3);
        assert_eq!(index_chunks(&mut resumed).unwrap().chunks_created, 0);
        fs::rename(&offline, &log.claude).unwrap();
        assert_eq!(fs::metadata(&log.file).unwrap().modified().unwrap(), mtime);
        if current {
            assert_eq!(opts.scan(&mut conn, true).indexed, 0);
            assert_eq!(index_chunks(&mut conn).unwrap().chunks_created, 0);
        }
        assert_eq!(embed_test_chunks(&mut conn), 3);
        let before = conn.strings(VECTOR_IDENTITIES);
        let expected = if current {
            rewrite_reuse_conversation(&log.file, &ORIGINAL);
            Some(before.as_slice())
        } else {
            assert_eq!(
                conn.strings(EMBEDDED_CONTENTS),
                ["obsolete parser output\nobsolete parser output"; 3]
            );
            None
        };
        assert_chunk_update(&mut conn, &opts, expected, &ORIGINAL);
        assert_vectors_match_a_rebuild(&mut conn, &log);
    }
}

#[test]
fn a_second_chunk_pass_on_the_same_connection_chunks_a_rebuilt_session_whose_messages_keep_their_rowids()
 {
    let (log, mut conn) = indexed_reuse_log();
    assert_eq!(index_chunks(&mut conn).unwrap().chunks_created, 3);
    assert_eq!(log.opts(true).scan(&mut conn, true).indexed, 1);
    assert_chunk_pass(&mut conn, 1, 0, 3);
    assert_eq!(
        conn.strings(CHUNK_RANGES),
        expected_ranges(&ORIGINAL, 1..),
        "the rebuild stores the messages under rowids 1 to 6 again, the rows the first pass staged"
    );
}

#[test]
fn reconciliation_rollback_and_failed_inference_preserve_reusable_work_for_resume() {
    let (log, mut conn) = SessionLogs::with_index("claude", "reuse.jsonl");
    let path = &log.file;
    let opts = log.opts(false);
    write_conversation(path, &["stable\nanswer", "tail"]);
    opts.scan_and_chunk(&mut conn, true);
    let stable = conn.scalar::<i64>(
        "SELECT id FROM qa_chunks WHERE content = 'stable\nanswer'",
        [],
    );
    seed_text_vector(&conn, stable, "stable\nanswer");
    let before = conn.strings(VECTOR_CONTENTS);
    write_conversation(path, &["stable\nanswer", "tail\nnew tail"]);
    conn.batch("CREATE TEMP TRIGGER fail_reconcile BEFORE UPDATE OF chunks_indexed ON sessions BEGIN SELECT RAISE(ABORT, 'reconciliation failed'); END;");
    assert_eq!(
        index_from_dirs_observed(&mut conn, &opts, || true, &Observer::default())
            .err()
            .map(|error| error.to_string())
            .as_deref(),
        Some("reconciliation failed")
    );
    assert_eq!(conn.strings(VECTOR_CONTENTS), before);
    conn.assert_strings(MESSAGE_TEXT, &["stable", "answer", "tail"]);
    conn.batch("DROP TRIGGER fail_reconcile;");
    let mut writer = log.open_index();
    assert_eq!(opts.scan(&mut writer, true).indexed, 1);
    assert_eq!(
        index_chunks(&mut writer).unwrap().chunks_created,
        0,
        "the reconciliation already chunked the rewritten log"
    );
    assert_eq!(conn.strings(VECTOR_CONTENTS), before);
    assert_eq!(
        embed_pending(&mut conn, &MockEmbedder::failing_after(0))
            .unwrap()
            .failed_count,
        1
    );
    assert_eq!(conn.strings(VECTOR_CONTENTS), before);
    drop(conn);
    drop(writer);
    let mut conn = log.open_index();
    assert_eq!(opts.scan(&mut conn, true).indexed, 0);
    assert_eq!(index_chunks(&mut conn).unwrap().chunks_created, 0);
    assert_eq!(embed_test_chunks(&mut conn), 1);
    assert_eq!(
        conn.strings(EMBEDDED_CONTENTS),
        ["stable\nanswer", "tail\nnew tail"]
    );
}

#[test]
fn removing_pending_chunks_also_removes_vectors_left_on_their_ids() {
    let (log, mut conn) = embedded_reuse_conversation();
    let tail = conn.scalar::<i64>("SELECT id FROM qa_chunks WHERE content = ?", [TAIL]);
    conn.run("UPDATE qa_chunks SET embedded = 0 WHERE id = ?", [tail]);
    rewrite_reuse_conversation(&log.file, &[DUPLICATE, DUPLICATE]);
    log.opts(false).scan_and_chunk(&mut conn, true);
    conn.assert_count("qa_chunks", 2);
    conn.assert_count("vec_chunks", 2);
    assert_eq!(
        conn.scalar::<i64>("SELECT count(*) FROM vec_chunks WHERE rowid = ?", [tail]),
        0
    );
}

#[test]
fn appending_to_an_old_conversation_keeps_its_range_local() {
    let (log, mut conn) = embedded_reuse_conversation();
    conn.batch(
        "INSERT INTO messages(rowid,session_id,role,text) VALUES (100000,'other','user','distant')",
    );
    rewrite_reuse_conversation(&log.file, &[DUPLICATE, DUPLICATE, TAIL, "new"]);
    log.opts(false).scan_and_chunk(&mut conn, true);
    assert_eq!(
        conn.strings(CHUNK_RANGES),
        expected_ranges(&[DUPLICATE, DUPLICATE, TAIL, "new"], 100001..)
    );
    assert_eq!(embed_test_chunks(&mut conn), 1);
    assert_vectors_match_a_rebuild(&mut conn, &log);
}

#[test]
fn changing_only_the_role_replaces_the_stored_message() {
    let (log, mut conn) = indexed_reuse_log();
    index_chunks(&mut conn).unwrap();
    rewrite_reuse_conversation(&log.file, &["duplicate", "same answer", DUPLICATE, TAIL]);
    assert_eq!(log.opts(false).scan(&mut conn, true).indexed, 1);
    conn.assert_strings(
        "SELECT role FROM messages ORDER BY rowid",
        &["user", "user", "user", "assistant", "user", "assistant"],
    );
}

#[test]
fn matching_text_beyond_the_owned_range_is_not_reused() {
    let (log, mut conn) = indexed_reuse_log();
    index_chunks(&mut conn).unwrap();
    conn.set_message_range("reuse", Some(1), Some(5));
    rewrite_reuse_conversation(&log.file, &ORIGINAL);
    assert_eq!(log.opts(false).scan(&mut conn, true).indexed, 1);
    conn.assert_strings(
        "SELECT text FROM messages WHERE rowid = 6",
        &["tail answer"],
    );
    assert_eq!(conn.strings(CHUNK_RANGES), expected_ranges(&ORIGINAL, 7..));
}

#[test]
fn reusing_identical_text_repairs_only_stale_ranges_without_replacing_vectors() {
    let (log, mut conn) = embedded_reuse_conversation();
    let before = conn.strings(VECTOR_IDENTITIES);
    conn.batch(
        "UPDATE qa_chunks SET src_rowid_lo = NULL WHERE id = 2;
         UPDATE qa_chunks SET src_rowid_hi = 99 WHERE id = 3;
         CREATE TEMP TRIGGER reject_unchanged BEFORE UPDATE ON qa_chunks
         WHEN OLD.id = 1 BEGIN SELECT RAISE(ABORT, 'unchanged chunk updated'); END;",
    );
    rewrite_reuse_conversation(&log.file, &ORIGINAL);
    assert_eq!(log.opts(false).scan(&mut conn, true).indexed, 1);
    assert_eq!(conn.strings(VECTOR_IDENTITIES), before);
    assert_eq!(conn.strings(CHUNK_RANGES), expected_ranges(&ORIGINAL, 1..));
}

#[test]
fn reused_chunks_follow_the_timestamp_of_the_reparsed_session() {
    let (log, mut conn) = embedded_reuse_conversation();
    let before = conn.strings(VECTOR_IDENTITIES);
    conn.batch(
        "CREATE TEMP TRIGGER reject_repeated_timestamp BEFORE UPDATE ON qa_chunks
         WHEN OLD.timestamp IS NEW.timestamp BEGIN SELECT RAISE(ABORT, 'unchanged timestamp updated'); END;",
    );
    for (i, millis) in [42, 43, 43].into_iter().enumerate() {
        let metadata = format!(r#"{{"timestamp":"1970-01-01T00:00:00.{millis:03}Z"}}"#);
        rewrite_with_mtime(
            &log.file,
            format!("{metadata}\n{}", conversation(&ORIGINAL)),
            SystemTime::now() + Duration::from_secs(10 + i as u64),
        );
        assert_eq!(log.opts(false).scan(&mut conn, true).indexed, 1);
        assert_eq!(
            conn.scalar::<i64>(
                "SELECT count(*) FROM qa_chunks WHERE timestamp = ?",
                [millis]
            ),
            3
        );
        assert_eq!(conn.strings(VECTOR_IDENTITIES), before);
    }
}
