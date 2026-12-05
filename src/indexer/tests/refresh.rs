use super::*;

#[test]
fn both_log_formats_reconcile_first_turns_size_changes_and_metadata_only_logs() {
    for (source, question, answer, metadata) in [
        (
            "claude",
            FRESHNESS_QUESTION,
            FRESHNESS_ANSWER,
            CLAUDE_METADATA_ONLY,
        ),
        ("codex", CODEX_QUESTION, CODEX_ANSWER, CODEX_METADATA_ONLY),
    ] {
        let (log, mut conn) = SessionLogs::with_index(source, "s.jsonl");
        let opts = log.opts(false);
        let t0 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let submillisecond = Duration::from_micros(500);
        let t1 = t0 + Duration::from_secs(10);
        let appended = format!("{question}{answer}");
        let original = &["original question"][..];
        let marker = "<command-message>clear</command-message>";
        let marked = log.file.with_file_name("marked.jsonl");
        let first_user = question.replace("original question", marker);
        fs::write(&marked, format!("{answer}{first_user}{question}")).unwrap();
        rewrite_with_mtime(&log.file, question, t0);
        assert_eq!(opts.scan(&mut conn, true).indexed, 2);
        conn.assert_strings(
            "SELECT json_array(session_id, session_type) FROM sessions ORDER BY session_id",
            &[r#"["marked","automated"]"#, r#"["s","interactive"]"#],
        );
        fs::remove_file(marked).unwrap();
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
                opts.scan(&mut conn, true).indexed,
                updated,
                "{source}: {body}"
            );
            assert_eq!(conn.strings(MESSAGE_TEXT), expected);
            if expected.is_empty() {
                conn.assert_strings("SELECT json_array(session_id, message_rowid_lo, message_rowid_hi) FROM sessions",
                    &[r#"["s",1,0]"#],
                );
            }
            index_chunks(&mut conn).unwrap();
            if body == appended {
                conn.assert_count("sessions", 1);
                for term in expected {
                    let hits: i64 = conn.scalar(
                        "SELECT count(*) FROM messages WHERE messages MATCH ?",
                        [term],
                    );
                    assert_eq!(hits, 1, "{source}: {term}");
                }
            }
            if body == question || body.is_empty() {
                opts.assert_scan_counts(&mut conn, true, &[("files_unchanged", 1)]);
            }
        }
        assert!(conn.strings(CHUNK_CONTENT).is_empty());
    }
}

#[test]
fn metadata_only_reindex_applies_provenance_only_to_the_matching_session() {
    for previous in ["interactive", "automated"] {
        for claimed in ["session-a", "session-b"] {
            let (log, mut conn) = SessionLogs::with_index("codex", "rollout-test.jsonl");
            let opts = log.opts(false);
            let t0 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
            rewrite_with_mtime(&log.file, SESSION_A_LOG, t0);
            opts.scan_and_chunk(&mut conn, true);
            assert_eq!(embed_test_chunks(&mut conn), 1);
            conn.seed_session_file("session-a", "/saved.rs");
            conn.run("UPDATE sessions SET session_type = ?", [previous]);
            let original = stored_session_rows(&conn, None);
            let metadata = serde_json::json!({"type":"session_meta", "payload":{"id":claimed, "source":{"subagent":"review"}}});
            rewrite_with_mtime(
                &log.file,
                metadata.to_string(),
                t0 + Duration::from_secs(10),
            );
            let same_id = claimed == "session-a";
            for updates in [usize::from(same_id), 0] {
                assert_eq!(opts.scan_and_chunk(&mut conn, true).scan.indexed, updates);
                let saved = stored_session_rows(&conn, None);
                if same_id {
                    let session = "SELECT json_array(session_id, session_type, message_rowid_lo, message_rowid_hi) FROM sessions";
                    assert_eq!(conn.strings(session), [r#"["session-a","automated",1,0]"#]);
                    assert!(saved[1..].iter().all(Vec::is_empty));
                } else {
                    assert_eq!(saved, original);
                }
                reclassify_sessions(&mut conn, true, false).unwrap();
                assert_eq!(stored_session_rows(&conn, None), saved);
            }
        }
    }
}
