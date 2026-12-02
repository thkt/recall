use super::*;

const ROLLOUT_NAME: &str = "rollout-2026-04-27T00-00-00-01900000-0000-7000-8000-000000000001.jsonl";
const ROLLOUT_TURNS: &str = concat!(
    r#"{"timestamp":"2026-04-27T00:00:01Z","type":"response_item","payload":{"role":"user","content":[{"type":"input_text","text":"which flag disables the cache"}]}}"#,
    "\n",
    r#"{"timestamp":"2026-04-27T00:00:02Z","type":"response_item","payload":{"role":"assistant","content":[{"type":"output_text","text":"pass --no-cache"}]}}"#,
    "\n",
);

const ROLLOUT_META: &str = r#"{"timestamp":"2026-04-27T00:00:00Z","type":"session_meta","payload":{"id":"01900000-0000-7000-8000-000000000001","cwd":"/proj"}}"#;

#[test]
fn codex_rollouts_keep_their_identity_and_vectors_through_compression_and_relocation() {
    for archive in [false, true] {
        for body in [
            format!("{ROLLOUT_META}\n{ROLLOUT_TURNS}"),
            ROLLOUT_TURNS.into(),
        ] {
            let (_db, mut conn) = setup_test_db();
            let roots = CodexRoots::new();
            let opts = IndexOptions {
                codex_archived_dir: archive.then_some(roots.archived.as_path()),
                ..roots.opts()
            };
            let plain = roots.day.join(ROLLOUT_NAME);
            let mut compressed = plain.with_added_extension("zst");
            fs::write(&plain, &body).unwrap();
            fs::write(&compressed, zstd::encode_all(body.as_bytes(), 0).unwrap()).unwrap();

            let first = scan_and_chunk(&mut conn, &opts, true);
            assert_eq!((first.indexed, first.total_sessions), (1, 1));
            assert_eq!(embed_test_chunks(&mut conn), 1);
            let identity = |conn: &Connection| {
                collect_strings(
                    conn,
                    "SELECT json_array(session_id, slug, project, timestamp) FROM sessions",
                )
            };
            let owner = |conn: &Connection| collect_strings(conn, "SELECT file_path FROM sessions");
            let saved = identity(&conn);
            let vectors = chunk_vectors_without_ids(&conn);
            assert!(!vectors.is_empty());
            assert_eq!(index_from_dirs(&mut conn, &opts, true).unwrap().indexed, 0);
            assert_eq!(owner(&conn), [plain.to_str().unwrap()]);

            if archive {
                let archived = roots.archived.join(compressed.file_name().unwrap());
                fs::rename(&compressed, &archived).unwrap();
                compressed = archived;
            }
            fs::remove_file(&plain).unwrap();
            let moved = scan_and_chunk(&mut conn, &opts, true);
            assert_eq!(moved.total_sessions, 1);
            assert!(moved.skipped_roots.is_empty());
            assert_reported_diagnostics(moved.unresolved_files, &conn, &[]);
            assert_eq!(owner(&conn), [compressed.to_str().unwrap()]);
            assert_eq!(identity(&conn), saved);
            assert_eq!(chunk_vectors_without_ids(&conn), vectors);

            // A shadowed archive still exists, but cannot supply legacy file links.
            let twin = compressed.with_extension("");
            conn.execute("UPDATE sessions SET files_scanned = NULL", [])
                .unwrap();
            for shadowed in [true, false] {
                if shadowed {
                    fs::write(&twin, "").unwrap();
                } else {
                    fs::remove_file(&twin).unwrap();
                }
                let scan = index_from_dirs(&mut conn, &opts, true).unwrap();
                settle(&mut conn, scan, &Observer::default()).unwrap();
                assert_eq!(
                    query_i64(
                        &conn,
                        "SELECT COUNT(*) FROM sessions WHERE files_scanned IS NULL"
                    ),
                    i64::from(shadowed)
                );
                assert_eq!(owner(&conn), [compressed.to_str().unwrap()]);
                assert_eq!(identity(&conn), saved);
                assert_eq!(chunk_vectors_without_ids(&conn), vectors);
            }
        }
    }
}

#[test]
fn only_supported_session_logs_are_indexed_and_a_broken_codex_frame_keeps_its_own_diagnostic() {
    let roots = CodexRoots::new();
    fs::create_dir_all(&roots.claude).unwrap();
    // A matching basename in another root is a separate log.
    let good = roots
        .archived
        .join(ROLLOUT_NAME)
        .with_added_extension("zst");
    let corrupt = roots.day.join(rollout_name(3)).with_added_extension("zst");
    fs::write(roots.day.join(ROLLOUT_NAME), ROLLOUT_TURNS).unwrap();
    let frame = zstd::encode_all(rollout_body(2, "compressed").as_bytes(), 0).unwrap();
    fs::write(&good, &frame).unwrap();
    let claude = zstd::encode_all(FRESHNESS_QUESTION.as_bytes(), 0).unwrap();
    for (dir, name, bytes) in [
        (&roots.claude, "a.jsonl.zst", claude.as_slice()),
        (&roots.claude, "b.zst", &claude),
        (&roots.claude, "c.jsonl.gz", FRESHNESS_QUESTION.as_bytes()),
        (&roots.day, "b.zst", &frame),
        (&roots.day, "c.jsonl.gz", rollout_body(4, "gz").as_bytes()),
    ] {
        fs::write(dir.join(name), bytes).unwrap();
    }
    for broken in [false, true] {
        let (_db, mut conn) = setup_test_db();
        let mut diagnostics = Vec::new();
        if broken {
            fs::write(&corrupt, &frame[..frame.len() / 2]).unwrap();
            diagnostics.push(diagnostic(&corrupt, Source::Codex, NO_LINE_ERRORS, true));
        }
        let observer = Observer::default();
        let scan = index_from_dirs_observed(&mut conn, &roots.opts(), true, &observer).unwrap();
        assert_eq!(
            observer.snapshot()["counts"]["files_discovered"],
            2 + usize::from(broken)
        );
        assert_eq!((scan.indexed, scan.total_sessions), (2, 2));
        assert_eq!(
            session_ids(&conn),
            [
                "01900000-0000-7000-8000-000000000002",
                ROLLOUT_NAME.strip_suffix(".jsonl").unwrap()
            ]
        );
        assert_eq!(
            collect_strings(&conn, "SELECT file_path FROM sessions ORDER BY session_id"),
            [
                good.to_str().unwrap(),
                roots.day.join(ROLLOUT_NAME).to_str().unwrap()
            ]
        );
        index_chunks(&mut conn).unwrap();
        assert_reported_diagnostics(scan.unresolved_files, &conn, &diagnostics);
    }
}

fn rollout_name(n: u8) -> String {
    format!("rollout-2026-04-27T00-00-00-01900000-0000-7000-8000-0000000000{n:02}.jsonl")
}

fn rollout_body(n: u8, topic: &str) -> String {
    format!(
        r#"{{"timestamp":"2026-04-27T00:00:00Z","type":"session_meta","payload":{{"id":"01900000-0000-7000-8000-0000000000{n:02}","cwd":"/proj"}}}}
{{"timestamp":"2026-04-27T00:00:01Z","type":"response_item","payload":{{"role":"user","content":[{{"type":"input_text","text":"{topic} question"}}]}}}}
"#
    )
}

struct CodexRoots {
    tmp: TempDir,
    claude: PathBuf,
    sessions: PathBuf,
    day: PathBuf,
    archived: PathBuf,
}

impl CodexRoots {
    fn new() -> Self {
        let tmp = TempDir::new().unwrap();
        let claude = tmp.path().join("claude_projects");
        let sessions = tmp.path().join(".codex/sessions");
        let day = sessions.join("2026/04/27");
        let archived = tmp.path().join(".codex/archived_sessions");
        fs::create_dir_all(&day).unwrap();
        fs::create_dir_all(&archived).unwrap();
        Self {
            tmp,
            claude,
            sessions,
            day,
            archived,
        }
    }

    fn opts(&self) -> IndexOptions<'_> {
        IndexOptions {
            force: false,
            claude_dir: &self.claude,
            codex_dir: &self.sessions,
            codex_archived_dir: Some(&self.archived),
        }
    }
}

#[test]
fn archive_loss_and_recovery_reconcile_only_confirmed_missing_sessions_and_diagnostics() {
    let (_db, mut conn) = setup_test_db();
    let roots = CodexRoots::new();
    let ids = [1, 2, 3].map(|n| format!("01900000-0000-7000-8000-0000000000{n:02}"));
    for (n, dir, topic) in [
        (1, &roots.day, "live"),
        (2, &roots.archived, "archived"),
        (3, &roots.day, "deleted"),
    ] {
        fs::write(dir.join(rollout_name(n)), rollout_body(n, topic)).unwrap();
    }
    let unreadable = [
        roots.archived.join(format!("{}.zst", rollout_name(4))),
        roots.day.join(format!("{}.zst", rollout_name(5))),
    ];
    let mut truncated = zstd::encode_all(rollout_body(4, "broken").as_bytes(), 0).unwrap();
    truncated.truncate(truncated.len() / 2);
    for path in &unreadable {
        fs::write(path, &truncated).unwrap();
    }
    let diagnostics = unreadable
        .each_ref()
        .map(|path| diagnostic(path, Source::Codex, NO_LINE_ERRORS, true));
    let mut scan = |sessions: &[String], reports: &[FileParseDiagnostics]| {
        let stats = scan_and_chunk(&mut conn, &roots.opts(), true);
        assert_eq!(stats.total_sessions, sessions.len());
        assert_eq!(session_ids(&conn), sessions);
        assert_reported_diagnostics(stats.unresolved_files, &conn, reports);
        stats
    };
    assert!(scan(&ids, &diagnostics).skipped_roots.is_empty());

    fs::remove_dir_all(&roots.archived).unwrap();
    fs::remove_file(roots.day.join(rollout_name(3))).unwrap();
    fs::remove_file(&unreadable[1]).unwrap();
    let incomplete = roots.sessions.join("deep");
    fs::create_dir_all(incomplete.join("a/b/c/d/e/f/g/h/i")).unwrap();
    let partial = scan(&ids, &diagnostics);
    assert_eq!(
        skipped_roots(&partial),
        [(Source::Codex, SkippedReason::IncompleteEnumeration, 2)]
    );

    fs::remove_dir_all(incomplete).unwrap();
    let missing = scan(&ids[..2], &diagnostics[..1]);
    assert_eq!(
        skipped_roots(&missing),
        [(Source::Codex, SkippedReason::SomeRootsMissing, 1)]
    );
    let note = &missing.skipped_roots[0];
    assert_eq!(note.reason.as_str(), "missing_root");
    assert_eq!(
        note.note(),
        "a codex root is unavailable — preserved 1 existing session(s) under it and reconciled the rest; re-run `recall index` once the root is back so a full scan can reconcile them"
    );

    fs::create_dir(&roots.archived).unwrap();
    assert!(scan(&ids[..1], &[]).skipped_roots.is_empty());
    fs::remove_dir(&roots.archived).unwrap();
    fs::remove_file(roots.day.join(rollout_name(1))).unwrap();
    assert!(scan(&[], &[]).skipped_roots.is_empty());
}

#[test]
fn an_unreadable_archive_or_parent_preserves_logs_moved_out_of_the_live_root() {
    use std::os::unix::fs::PermissionsExt;
    for lock_parent in [false, true] {
        let (_db, mut conn) = setup_test_db();
        let roots = CodexRoots::new();
        let parent = roots.tmp.path().join("separate");
        let archive = parent.join("archive");
        fs::create_dir_all(&archive).unwrap();
        let opts = IndexOptions {
            codex_archived_dir: Some(&archive),
            ..roots.opts()
        };
        let moved = roots.day.join(rollout_name(3));
        fs::write(roots.day.join(rollout_name(1)), rollout_body(1, "live")).unwrap();
        fs::write(archive.join(rollout_name(2)), rollout_body(2, "archived")).unwrap();
        fs::write(&moved, rollout_body(3, "moved")).unwrap();
        index_from_dirs(&mut conn, &opts, true).unwrap();
        let before = session_ids(&conn);
        assert_eq!(before.len(), 3);
        fs::rename(moved, archive.join(rollout_name(3))).unwrap();
        let locked = if lock_parent { &parent } else { &archive };
        let permissions = fs::metadata(locked).unwrap().permissions();
        fs::set_permissions(locked, fs::Permissions::from_mode(0o000)).unwrap();
        let stats = index_from_dirs(&mut conn, &opts, true);
        fs::set_permissions(locked, permissions).unwrap();
        assert_eq!(
            skipped_roots(&stats.unwrap()),
            [(Source::Codex, SkippedReason::IncompleteEnumeration, 2)]
        );
        assert_eq!(session_ids(&conn), before);
    }
}

#[test]
fn a_rewritten_archive_log_can_replace_only_the_session_it_still_owns() {
    let new_body = rollout_body(2, "renamed");
    let inherited = (1, "live", Some("inherited question"));
    let renamed = (2, "archive", Some("renamed question"));
    let empty = (1, "archive", None);
    for (has_heir, body, updated, empty_files, expected) in [
        (false, new_body.as_str(), 1, 0, vec![renamed]),
        (true, new_body.as_str(), 2, 0, vec![inherited, renamed]),
        (false, ROLLOUT_META, 1, 0, vec![empty]),
        (true, ROLLOUT_META, 1, 1, vec![inherited]),
    ] {
        let (_db, mut conn) = setup_test_db();
        let roots = CodexRoots::new();
        let archive = roots.archived.join("rollout-a.jsonl");
        let live = roots.day.join("rollout-b.jsonl");
        fs::write(&archive, rollout_body(1, "first")).unwrap();
        index_from_dirs(&mut conn, &roots.opts(), true).unwrap();
        if has_heir {
            fs::write(&live, rollout_body(1, "inherited")).unwrap();
        }
        fs::write(&archive, body).unwrap();

        let observer = Observer::default();
        let stats = index_from_dirs_observed(&mut conn, &roots.opts(), true, &observer).unwrap();
        assert_eq!(stats.indexed, updated);
        assert_eq!(observer.snapshot()["counts"]["files_empty"], empty_files);
        let mut owners = Vec::new();
        let mut messages = Vec::new();
        for (id, owner, question) in expected {
            let session = format!("01900000-0000-7000-8000-0000000000{id:02}");
            let path = if owner == "live" { &live } else { &archive };
            owners.push(serde_json::json!([session, path]).to_string());
            if let Some(question) = question {
                messages.push(serde_json::json!([session, question]).to_string());
            }
        }
        assert_eq!(
            collect_strings(
                &conn,
                "SELECT json_array(session_id, file_path) FROM sessions ORDER BY session_id"
            ),
            owners
        );
        assert_eq!(collect_strings(&conn, MESSAGES_BY_SESSION), messages);
    }
}
