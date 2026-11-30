use super::*;

#[test]
fn both_log_formats_reconcile_size_changes_and_keep_incomplete_writes() {
    for (source, question, answer, metadata) in [
        (
            "claude",
            FRESHNESS_QUESTION,
            FRESHNESS_ANSWER,
            CLAUDE_METADATA_ONLY,
        ),
        ("codex", CODEX_QUESTION, CODEX_ANSWER, CODEX_METADATA_ONLY),
    ] {
        let (_dir, mut conn) = setup_test_db();
        let log = OneLog::new(source, "s.jsonl");
        let opts = log.opts();
        let t0 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let submillisecond = Duration::from_micros(500);
        let t1 = t0 + Duration::from_secs(10);
        let appended = format!("{question}{answer}");
        let original = &["original question"][..];
        // The next run may start before the previous one has built its chunks.
        rewrite_with_mtime(&log.file, question, t0);
        assert_eq!(index_from_dirs(&mut conn, &opts, true).unwrap().indexed, 1);
        let conversation = &["original question", "appended answer"][..];
        for (body, mtime, updated, expected) in [
            (appended.as_str(), t1, 1, conversation),
            (question, t0, 1, original),
            ("{", t0, 0, original),
            (&appended, t0, 1, conversation),
            (question, t0 + submillisecond, 1, original),
            (metadata, t0 + submillisecond, 1, &[]),
            (question, t1, 1, original),
            ("", t1 + submillisecond, 1, &[]),
        ] {
            rewrite_with_mtime(&log.file, body, mtime);
            assert_eq!(fs::metadata(&log.file).unwrap().modified().unwrap(), mtime);
            assert_eq!(
                scan_and_chunk(&mut conn, &opts, true).indexed,
                updated,
                "{source}: {body}"
            );
            assert_eq!(
                collect_strings(&conn, "SELECT text FROM messages ORDER BY rowid"),
                expected
            );
            if body == appended {
                assert_eq!(query_i64(&conn, "SELECT count(*) FROM sessions"), 1);
                for term in expected {
                    let hits: i64 = conn
                        .query_row(
                            "SELECT count(*) FROM messages WHERE messages MATCH ?",
                            [term],
                            |row| row.get(0),
                        )
                        .unwrap();
                    assert_eq!(hits, 1, "{source}: {term}");
                }
            }
            if body == question || body.is_empty() {
                let counts = counts_of_an_index_and_chunk_pass(&mut conn, &opts, true);
                assert_eq!(counts["files_updated"], 0);
                assert_eq!(counts["files_unchanged"], 1);
            }
        }
        assert!(collect_strings(&conn, "SELECT content FROM qa_chunks").is_empty());
    }
}

const SESSION_A_SUBAGENT_METADATA: &str =
    r#"{"type":"session_meta","payload":{"id":"session-a","source":{"subagent":"review"}}}"#;
const SESSION_B_SUBAGENT_METADATA: &str =
    r#"{"type":"session_meta","payload":{"id":"session-b","source":{"subagent":"review"}}}"#;

#[test]
fn metadata_only_reindex_applies_provenance_only_to_the_matching_session() {
    for previous in ["interactive", "automated"] {
        for (metadata, same_id) in [
            (SESSION_A_SUBAGENT_METADATA, true),
            (SESSION_B_SUBAGENT_METADATA, false),
        ] {
            let (_dir, mut conn) = setup_test_db();
            let log = OneLog::new("codex", "rollout-test.jsonl");
            let opts = log.opts();
            let t0 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
            rewrite_with_mtime(&log.file, SESSION_A_LOG, t0);
            scan_and_chunk(&mut conn, &opts, true);
            conn.execute("UPDATE sessions SET session_type = ?", [previous])
                .unwrap();
            rewrite_with_mtime(&log.file, metadata, t0 + Duration::from_secs(10));
            let expected_type = if same_id { "automated" } else { previous };
            let messages = if same_id {
                &[][..]
            } else {
                &["original question"]
            };
            for updates in [usize::from(same_id), 0] {
                assert_eq!(scan_and_chunk(&mut conn, &opts, true).indexed, updates);
                assert_eq!(
                    collect_strings(&conn, "SELECT session_id FROM sessions"),
                    ["session-a"]
                );
                assert_eq!(
                    collect_strings(&conn, "SELECT text FROM messages ORDER BY rowid"),
                    messages
                );
                assert_eq!(
                    collect_strings(&conn, "SELECT session_type FROM sessions"),
                    [expected_type]
                );
                reclassify_sessions(&mut conn, true, false).unwrap();
                assert_eq!(
                    collect_strings(&conn, "SELECT session_type FROM sessions"),
                    [expected_type]
                );
            }
        }
    }
}
