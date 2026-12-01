use super::*;
use crate::search::{SearchOptions, search};

const REUSE_CONVERSATION: [(&str, &str); 6] = [
    ("user", "duplicate"),
    ("assistant", "same answer"),
    ("user", "duplicate"),
    ("assistant", "same answer"),
    ("user", "tail question"),
    ("assistant", "tail answer"),
];

fn reuse_log() -> OneLog {
    let log = OneLog::new("claude", "reuse.jsonl");
    write_reuse_conversation(&log.file, &REUSE_CONVERSATION);
    log
}

fn embedded_reuse_conversation(conn: &mut Connection) -> OneLog {
    let log = reuse_log();
    assert_eq!(index_from_dirs(conn, &log.opts(), true).unwrap().indexed, 1);
    assert_eq!(index_chunks(conn).unwrap().chunks_created, 3);
    assert_eq!(embed_test_chunks(conn), 3);
    store_an_unrelated_message_so_a_reread_log_gets_new_rowids(conn);
    log
}

fn store_an_unrelated_message_so_a_reread_log_gets_new_rowids(conn: &Connection) {
    conn.execute(
        "INSERT INTO messages (session_id, role, text) VALUES ('other', 'user', 'unrelated')",
        [],
    )
    .unwrap();
}

fn rewrite_reuse_conversation(path: &Path, messages: &[(&str, &str)]) {
    rewrite_with_mtime(
        path,
        &reuse_conversation(messages),
        SystemTime::now() + Duration::from_secs(10),
    );
}

const UNCHANGED_REUSE_CHUNK_RANGES: [&str; 3] = [
    r#"["duplicate\nsame answer",8,9]"#,
    r#"["duplicate\nsame answer",10,11]"#,
    r#"["tail question\ntail answer",12,13]"#,
];

#[derive(Clone, Copy)]
enum ExpectedChunks<'a> {
    ReuseVectors(&'a [String]),
    RechunkAll,
}

fn assert_chunk_update(
    conn: &mut Connection,
    opts: &IndexOptions,
    expected: ExpectedChunks,
    ranges: &[&str],
) {
    let (survivors, created, removed): (&[String], _, _) = match expected {
        ExpectedChunks::ReuseVectors(rows) => (
            rows,
            ranges.len() - rows.len(),
            UNCHANGED_REUSE_CHUNK_RANGES.len() - rows.len(),
        ),
        ExpectedChunks::RechunkAll => (&[], 0, 0),
    };
    let counts = counts_of_an_index_and_chunk_pass(conn, opts, true);
    for (key, expected) in [
        ("files_updated_committed", 1),
        ("chunks_matched_committed", survivors.len()),
        ("embeddings_reused_committed", survivors.len()),
        ("chunks_reconciled_created_committed", created),
        ("chunks_removed_committed", removed),
    ] {
        assert_eq!(counts[key], expected, "{key}");
    }
    assert_eq!(vector_rows_with_ids_and_generations(conn), survivors);
    assert_eq!(chunk_ranges(conn), ranges);
    let pending = ranges.len() - survivors.len();
    let observer = Observer::default();
    embed_pending_observed(
        conn,
        &MockEmbedder::new(),
        None,
        &EmbedOptions::default(),
        &observer,
    )
    .unwrap();
    let counts = &observer.snapshot()["counts"];
    assert_eq!(counts["inference_chunks"], pending);
    assert_eq!(counts["chunks_saved"], pending);
}

fn assert_vectors_match_a_rebuild(conn: &mut Connection, log: &OneLog) {
    let kept = chunk_vectors_without_ids(conn);
    scan_and_chunk(conn, &log.rebuild_opts(), true);
    embed_test_chunks(conn);
    assert_eq!(
        chunk_vectors_without_ids(conn),
        kept,
        "a fresh rebuild stores the same chunks and vectors"
    );
}

#[test]
fn conversation_edits_preserve_matching_vectors_and_recompute_their_message_ranges() {
    let [first, second, tail] = UNCHANGED_REUSE_CHUNK_RANGES;
    let appended = [
        &REUSE_CONVERSATION[..],
        &[
            ("user", "appended question"),
            ("assistant", "appended answer"),
        ],
    ]
    .concat();
    let continued = [
        &REUSE_CONVERSATION[..],
        &[("assistant", "continuation needle")],
    ]
    .concat();
    let replacement = [&REUSE_CONVERSATION[4..], &[("user", "replacement needle")]].concat();
    let duplicate = &REUSE_CONVERSATION[..2];
    let extended = "tail question\ntail answer\ncontinuation needle";
    let appended_range = r#"["appended question\nappended answer",14,15]"#;
    let extended_range = r#"["tail question\ntail answer\ncontinuation needle",12,14]"#;
    let changed_ranges = [
        r#"["tail question\ntail answer",8,9]"#,
        r#"["replacement needle",10,10]"#,
    ];
    let unchanged = &UNCHANGED_REUSE_CHUNK_RANGES[..];
    for (messages, retained, ranges, discard_first_vector) in [
        (&REUSE_CONVERSATION[..], 0..3, unchanged, false),
        (
            &appended,
            0..3,
            &[first, second, tail, appended_range],
            false,
        ),
        (&continued, 0..2, &[first, second, extended_range], false),
        (duplicate, 0..1, &[first], false),
        (duplicate, 0..1, &[first], true),
        (&replacement, 2..3, &changed_ranges, false),
    ] {
        let (_dir, mut conn) = setup_test_db();
        let log = embedded_reuse_conversation(&mut conn);
        if discard_first_vector {
            conn.execute_batch(
                "DELETE FROM vec_chunks WHERE chunk_id = (SELECT min(id) FROM qa_chunks);
                 UPDATE qa_chunks SET vec_rowid_lo = NULL, vec_rowid_hi = NULL
                 WHERE id = (SELECT min(id) FROM qa_chunks);",
            )
            .unwrap();
        }
        let before = vector_rows_with_ids_and_generations(&conn);
        conn.execute("UPDATE qa_chunks SET timestamp = 123", [])
            .unwrap();
        rewrite_reuse_conversation(&log.file, messages);
        assert_chunk_update(
            &mut conn,
            &log.opts(),
            ExpectedChunks::ReuseVectors(&before[retained]),
            ranges,
        );
        assert_eq!(
            query_i64(
                &conn,
                "SELECT count(*) FROM qa_chunks WHERE timestamp IS NOT NULL"
            ),
            0
        );
        if messages == continued {
            let results = search(&conn, "continuation", &SearchOptions::default()).unwrap();
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].excerpt, extended);
            let id = conn
                .query_row(
                    "SELECT id FROM qa_chunks WHERE content = ?",
                    [extended],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(results[0].chunk_id, Some(id));
        }
        assert_vectors_match_a_rebuild(&mut conn, &log);
    }
}

#[test]
fn rebuilding_or_changing_rules_replaces_every_chunk_and_vector() {
    for force in [false, true] {
        let (_dir, mut conn) = setup_test_db();
        let log = embedded_reuse_conversation(&mut conn);
        assert_eq!(vector_rows_with_ids_and_generations(&conn).len(), 3);
        if !force {
            conn.execute("UPDATE sessions SET chunks_indexed = 99", [])
                .unwrap();
        }
        let opts = IndexOptions {
            force,
            ..log.opts()
        };
        assert_chunk_update(
            &mut conn,
            &opts,
            ExpectedChunks::RechunkAll,
            &UNCHANGED_REUSE_CHUNK_RANGES,
        );
        assert_vectors_match_a_rebuild(&mut conn, &log);
    }
}

#[test]
fn the_parser_version_before_offline_chunking_decides_whether_vectors_can_be_reused() {
    for marker in [None, Some(-99), Some(-2)] {
        let (dir, mut conn) = setup_test_db();
        let log = reuse_log();
        let opts = log.opts();
        assert_eq!(index_from_dirs(&mut conn, &opts, true).unwrap().indexed, 1);
        let current = marker == Some(-2);
        if !current {
            conn.execute("UPDATE sessions SET chunks_indexed = ?", [marker])
                .unwrap();
            conn.execute("UPDATE messages SET text = 'obsolete parser output'", [])
                .unwrap();
        }
        store_an_unrelated_message_so_a_reread_log_gets_new_rowids(&conn);
        let mtime = fs::metadata(&log.file).unwrap().modified().unwrap();
        let offline = log.tmp.path().join("offline");
        fs::rename(&log.claude, &offline).unwrap();
        let mut resumed = open_db(&dir.path().join("test.db")).unwrap();
        let missing = index_from_dirs(&mut resumed, &opts, true).unwrap();
        assert_eq!((missing.indexed, missing.total_sessions), (0, 1));
        assert_eq!(
            skipped_roots(&missing),
            [(Source::Claude, SkippedReason::AllRootsMissing, 1)]
        );
        assert_eq!(index_chunks(&mut resumed).unwrap().chunks_created, 3);
        assert_eq!(index_chunks(&mut resumed).unwrap().chunks_created, 0);
        fs::rename(&offline, &log.claude).unwrap();
        assert_eq!(fs::metadata(&log.file).unwrap().modified().unwrap(), mtime);
        if current {
            assert_eq!(index_from_dirs(&mut conn, &opts, true).unwrap().indexed, 0);
            assert_eq!(index_chunks(&mut conn).unwrap().chunks_created, 0);
        }
        assert_eq!(embed_test_chunks(&mut conn), 3);
        let before = vector_rows_with_ids_and_generations(&conn);
        let expected = if current {
            rewrite_reuse_conversation(&log.file, &REUSE_CONVERSATION);
            ExpectedChunks::ReuseVectors(&before)
        } else {
            assert_eq!(
                embedded_contents(&conn),
                ["obsolete parser output\nobsolete parser output"; 3]
            );
            ExpectedChunks::RechunkAll
        };
        assert_chunk_update(&mut conn, &opts, expected, &UNCHANGED_REUSE_CHUNK_RANGES);
        assert_vectors_match_a_rebuild(&mut conn, &log);
    }
}

#[test]
fn a_second_chunk_pass_on_the_same_connection_chunks_a_rebuilt_session_whose_messages_keep_their_rowids()
 {
    let (_db_dir, mut conn) = setup_test_db();
    let log = reuse_log();
    assert_eq!(
        index_from_dirs(&mut conn, &log.opts(), true)
            .unwrap()
            .indexed,
        1
    );
    assert_eq!(index_chunks(&mut conn).unwrap().chunks_created, 3);
    assert_eq!(
        index_from_dirs(&mut conn, &log.rebuild_opts(), true)
            .unwrap()
            .indexed,
        1
    );
    let observer = Observer::default();

    index_chunks_observed(&mut conn, &observer).unwrap();

    assert_eq!(
        observer.snapshot()["counts"],
        serde_json::json!({
            "chunks_created_committed": 3,
            "sessions_chunk_pending": 1,
            "sessions_chunk_remaining": 0,
            "sessions_chunked_committed": 1,
            "sessions_chunked_empty": 0,
        })
    );
    assert_eq!(
        chunk_ranges(&conn),
        [
            r#"["duplicate\nsame answer",1,2]"#,
            r#"["duplicate\nsame answer",3,4]"#,
            r#"["tail question\ntail answer",5,6]"#,
        ],
        "the rebuild stores the messages under rowids 1 to 6 again, the rows the first pass staged"
    );
}

#[test]
fn reconciliation_rollback_and_failed_inference_preserve_reusable_work_for_resume() {
    let (db_dir, mut conn) = setup_test_db();
    let log = OneLog::new("claude", "reuse.jsonl");
    let path = &log.file;
    let opts = log.opts();
    write_reuse_conversation(
        path,
        &[
            ("user", "stable"),
            ("assistant", "answer"),
            ("user", "tail"),
        ],
    );
    scan_and_chunk(&mut conn, &opts, true);
    let stable = query_i64(
        &conn,
        "SELECT id FROM qa_chunks WHERE content = 'stable\nanswer'",
    );
    seed_chunk_vector(
        &conn,
        stable,
        0,
        &MockEmbedder::deterministic_vector("stable\nanswer"),
    );
    let before = chunk_vectors_without_ids(&conn);
    write_reuse_conversation(
        path,
        &[
            ("user", "stable"),
            ("assistant", "answer"),
            ("user", "tail"),
            ("assistant", "new tail"),
        ],
    );
    conn.execute_batch("CREATE TEMP TRIGGER fail_reconcile BEFORE UPDATE OF chunks_indexed ON sessions BEGIN SELECT RAISE(ABORT, 'reconciliation failed'); END;").unwrap();
    assert_eq!(
        index_from_dirs(&mut conn, &opts, true)
            .err()
            .map(|error| error.to_string())
            .as_deref(),
        Some("reconciliation failed")
    );
    assert_eq!(chunk_vectors_without_ids(&conn), before);
    assert_eq!(
        collect_strings(&conn, "SELECT text FROM messages ORDER BY rowid"),
        ["stable", "answer", "tail"]
    );
    conn.execute_batch("DROP TRIGGER fail_reconcile;").unwrap();
    let mut writer = open_db(&db_dir.path().join("test.db")).unwrap();
    assert_eq!(
        index_from_dirs(&mut writer, &opts, true).unwrap().indexed,
        1
    );
    assert_eq!(
        index_chunks(&mut writer).unwrap().chunks_created,
        0,
        "the reconciliation already chunked the rewritten log"
    );
    assert_eq!(chunk_vectors_without_ids(&conn), before);
    assert_eq!(
        embed_pending(&mut conn, &MockEmbedder::failing_after(0))
            .unwrap()
            .failed_count,
        1
    );
    assert_eq!(chunk_vectors_without_ids(&conn), before);
    drop(conn);
    drop(writer);
    let mut conn = open_db(&db_dir.path().join("test.db")).unwrap();
    assert_eq!(index_from_dirs(&mut conn, &opts, true).unwrap().indexed, 0);
    assert_eq!(index_chunks(&mut conn).unwrap().chunks_created, 0);
    assert_eq!(embed_test_chunks(&mut conn), 1);
    assert_eq!(
        embedded_contents(&conn),
        ["stable\nanswer", "tail\nnew tail"]
    );
}

#[test]
fn deleting_obsolete_chunks_removes_only_their_recorded_vectors() {
    for foreign_range in [false, true] {
        assert_vector_cleanup(true, foreign_range);
    }
}
