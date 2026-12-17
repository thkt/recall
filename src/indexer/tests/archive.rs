use super::*;
use crate::test_support::{parse_checked_session, turns};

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
        for (body, id, project, timestamp) in [
            (
                format!("{ROLLOUT_META}\n{ROLLOUT_TURNS}"),
                rollout_id(1),
                "/proj",
                1_777_248_000_000_i64,
            ),
            (
                ROLLOUT_TURNS.into(),
                ROLLOUT_NAME.trim_end_matches(".jsonl").to_owned(),
                "",
                1_777_248_001_000,
            ),
        ] {
            let (_dir, mut conn, mut opts, day) = archive_index();
            if !archive {
                opts.codex_archived_dir = None;
            }
            let plain = day.join(ROLLOUT_NAME);
            let mut compressed = plain.with_added_extension("zst");
            fs::write(&plain, &body).unwrap();
            fs::write(&compressed, zstd::encode_all(body.as_bytes(), 0).unwrap()).unwrap();

            let slug = "2026-04-27-01900000";
            for path in [&plain, &compressed] {
                let parsed = parse_checked_session(path, Source::Codex);
                let meta = &parsed.metadata;
                assert_eq!(meta.session_id, id);
                assert_eq!(meta.slug, slug);
                assert_eq!(meta.project, project);
                assert_eq!(meta.timestamp, Some(timestamp));
                assert_eq!(
                    turns(&parsed),
                    [
                        (Role::User, "which flag disables the cache"),
                        (Role::Assistant, "pass --no-cache")
                    ]
                );
                assert!(
                    parsed.origin.has_records
                        && !parsed.origin.automated()
                        && !parsed.origin.identity_conflict
                );
                assert!(parsed.diagnostics.is_empty());
            }
            let first = opts.scan_and_chunk(&mut conn, true).scan;
            first.assert_sessions(1, 0, 1);
            assert_eq!(embed_test_chunks(&mut conn), 1);
            let check_owner = |conn: &Connection, path: &Path| {
                let rows = conn.strings("SELECT json_array(session_id, slug, project, timestamp, file_path) FROM sessions");
                assert_eq!(
                    rows,
                    [serde_json::json!([id, slug, project, timestamp, path]).to_string()]
                );
            };
            check_owner(&conn, &plain);
            let vectors = conn.strings(VECTOR_CONTENTS);
            assert!(!vectors.is_empty());
            assert_eq!(opts.scan(&mut conn, true).indexed, 0);
            check_owner(&conn, &plain);

            if let Some(dir) = &opts.codex_archived_dir {
                let archived = dir.join(compressed.file_name().unwrap());
                fs::rename(&compressed, &archived).unwrap();
                compressed = archived;
            }
            fs::remove_file(&plain).unwrap();
            let moved = opts.scan_and_chunk(&mut conn, true).scan;
            assert_eq!(moved.total_sessions, 1);
            moved.assert_skipped(&[]);
            assert_reported_diagnostics(moved.unresolved_files, &conn, &[]);
            let check_moved = |conn: &Connection| {
                check_owner(conn, &compressed);
                assert_eq!(conn.strings(VECTOR_CONTENTS), vectors);
            };
            check_moved(&conn);
            fs::write(compressed.with_extension(""), "").unwrap();
            opts.scan(&mut conn, true);
            check_moved(&conn);
        }
    }
}

#[test]
fn only_supported_session_logs_are_indexed_and_a_broken_codex_frame_keeps_its_own_diagnostic() {
    for broken in [false, true] {
        let (_dir, mut conn, opts, day) = archive_index();
        let claude_dir = &opts.claude_dir;
        fs::create_dir_all(claude_dir).unwrap();
        let good = opts
            .codex_archived_dir
            .as_ref()
            .unwrap()
            .join(ROLLOUT_NAME)
            .with_added_extension("zst");
        let corrupt = day.join(rollout_name(3)).with_added_extension("zst");
        fs::write(day.join(ROLLOUT_NAME), ROLLOUT_TURNS).unwrap();
        let frame = zstd::encode_all(rollout_body(2, "compressed").as_bytes(), 0).unwrap();
        fs::write(&good, &frame).unwrap();
        let claude = zstd::encode_all(FRESHNESS_QUESTION.as_bytes(), 0).unwrap();
        for (dir, name, bytes) in [
            (claude_dir, "a.jsonl.zst", claude.as_slice()),
            (claude_dir, "b.zst", &claude),
            (claude_dir, "c.jsonl.gz", FRESHNESS_QUESTION.as_bytes()),
            (&day, "b.zst", &frame),
            (&day, "c.jsonl.gz", rollout_body(4, "gz").as_bytes()),
        ] {
            fs::write(dir.join(name), bytes).unwrap();
        }
        let mut diagnostics = Vec::new();
        if broken {
            fs::write(&corrupt, &frame[..frame.len() / 2]).unwrap();
            diagnostics.push(diagnostic(&corrupt, Source::Codex, [0; 3], true));
        }
        let observer = Observer::default();
        let scan = index_from_dirs_observed(&mut conn, &opts, true, &observer).unwrap();
        let counts = &observer.snapshot()["counts"];
        assert_eq!(counts["files_discovered"], 2 + usize::from(broken));
        scan.assert_sessions(2, 0, 2);
        let live = day.join(ROLLOUT_NAME);
        let expected = [
            ("01900000-0000-7000-8000-000000000002", good.as_path()),
            (ROLLOUT_NAME.strip_suffix(".jsonl").unwrap(), live.as_path()),
        ];
        let owners = conn
            .strings("SELECT json_array(session_id, file_path) FROM sessions ORDER BY session_id");
        assert_eq!(
            owners,
            expected.map(|row| serde_json::json!(row).to_string())
        );
        index_chunks(&mut conn).unwrap();
        assert_reported_diagnostics(scan.unresolved_files, &conn, &diagnostics);
    }
}

fn rollout_id(n: u8) -> String {
    format!("01900000-0000-7000-8000-0000000000{n:02}")
}

fn rollout_name(n: u8) -> String {
    format!("rollout-2026-04-27T00-00-00-{}.jsonl", rollout_id(n))
}

fn rollout_body(n: u8, topic: &str) -> String {
    let turn = codex_turn(&rollout_id(n), &format!("{topic} question"));
    format!("{turn}\n")
}

fn archive_index() -> (TempDir, Connection, IndexOptions, PathBuf) {
    let (dir, conn) = setup_test_db();
    let opts = IndexOptions::resolve(dir.path(), false, |_| None);
    let day = opts.codex_dir.join("2026/04/27");
    fs::create_dir_all(&day).unwrap();
    fs::create_dir(opts.codex_archived_dir.as_ref().unwrap()).unwrap();
    (dir, conn, opts, day)
}

fn seed_archive_owners(live: &Path, archive: &Path) -> [PathBuf; 3] {
    [
        (1, live, "live"),
        (2, archive, "archived"),
        (3, live, "third"),
    ]
    .map(|(n, dir, topic)| {
        let path = dir.join(rollout_name(n));
        fs::write(&path, rollout_body(n, topic)).unwrap();
        path
    })
}

#[test]
fn a_later_archive_is_indexed_even_when_the_live_root_is_missing_or_incomplete() {
    for incomplete in [false, true] {
        let (_dir, mut conn, opts, day) = archive_index();
        let archive = opts.codex_archived_dir.as_ref().unwrap();
        let [_, archived, _] = seed_archive_owners(&day, archive);
        opts.scan(&mut conn, true);
        fs::remove_dir_all(&opts.codex_dir).unwrap();
        if incomplete {
            fs::create_dir_all(opts.codex_dir.join("a/b/c/d/e/f/g/h/i/j")).unwrap();
        }
        fs::remove_file(archived).unwrap();
        fs::write(archive.join(rollout_name(4)), rollout_body(4, "new")).unwrap();
        let stats = opts.scan(&mut conn, true);
        let (expected, reason) = if incomplete {
            (vec![1, 2, 3, 4], SkippedReason::IncompleteEnumeration)
        } else {
            (vec![1, 3, 4], SkippedReason::SomeRootsMissing)
        };
        stats.assert_skipped(&[(Source::Codex, reason, expected.len() - 1)]);
        assert_eq!(
            conn.strings(SESSION_IDS),
            expected.into_iter().map(rollout_id).collect::<Vec<_>>()
        );
    }
}

#[test]
fn archive_loss_and_recovery_reconcile_only_confirmed_missing_sessions_and_diagnostics() {
    let (_dir, mut conn, opts, day) = archive_index();
    let archived = opts.codex_archived_dir.as_ref().unwrap();
    let ids = [1, 2, 3].map(rollout_id);
    let [live, _, deleted] = seed_archive_owners(&day, archived);
    let unreadable = [
        archived.join(format!("{}.zst", rollout_name(4))),
        day.join(format!("{}.zst", rollout_name(5))),
    ];
    let mut truncated = zstd::encode_all(rollout_body(4, "broken").as_bytes(), 0).unwrap();
    truncated.truncate(truncated.len() / 2);
    for path in &unreadable {
        fs::write(path, &truncated).unwrap();
    }
    let diagnostics = unreadable
        .each_ref()
        .map(|path| diagnostic(path, Source::Codex, [0; 3], true));
    let mut scan = |sessions: &[String], reports: &[FileParseDiagnostics]| {
        let stats = opts.scan_and_chunk(&mut conn, true).scan;
        assert_eq!(stats.total_sessions, sessions.len());
        assert_eq!(conn.strings(SESSION_IDS), sessions);
        assert_reported_diagnostics(stats.unresolved_files, &conn, reports);
        stats
    };
    scan(&ids, &diagnostics).assert_skipped(&[]);

    fs::remove_dir_all(archived).unwrap();
    fs::remove_file(deleted).unwrap();
    fs::remove_file(&unreadable[1]).unwrap();
    let incomplete = opts.codex_dir.join("deep");
    fs::create_dir_all(incomplete.join("a/b/c/d/e/f/g/h/i")).unwrap();
    let partial = scan(&ids, &diagnostics);
    partial.assert_skipped(&[(Source::Codex, SkippedReason::IncompleteEnumeration, 2)]);

    fs::remove_dir_all(incomplete).unwrap();
    let missing = scan(&ids[..2], &diagnostics[..1]);
    missing.assert_skipped(&[(Source::Codex, SkippedReason::SomeRootsMissing, 1)]);
    let note = &missing.skipped_roots[0];
    assert_eq!(serde_json::json!(note.reason), "missing_root");
    assert_eq!(
        note.note(),
        "a codex root is unavailable — preserved 1 existing session(s) under it and reconciled the rest; re-run `recall index` once the root is back so a full scan can reconcile them"
    );

    fs::create_dir(archived).unwrap();
    scan(&ids[..1], &[]).assert_skipped(&[]);
    fs::remove_dir(archived).unwrap();
    fs::remove_file(live).unwrap();
    scan(&[], &[]).assert_skipped(&[]);
}

#[test]
fn an_unreadable_archive_or_parent_preserves_logs_moved_out_of_the_live_root() {
    for lock_parent in [false, true] {
        let (dir, mut conn, mut opts, day) = archive_index();
        let parent = dir.path().join("separate");
        let archive = parent.join("archive");
        fs::create_dir_all(&archive).unwrap();
        opts.codex_archived_dir = Some(archive.clone());
        let [_, _, moved] = seed_archive_owners(&day, &archive);
        opts.scan(&mut conn, true);
        let before = conn.strings(SESSION_IDS);
        assert_eq!(before.len(), 3);
        fs::rename(moved, archive.join(rollout_name(3))).unwrap();
        let locked = if lock_parent { &parent } else { &archive };
        let _restore = temporary_mode(locked, 0);
        let stats = opts.scan(&mut conn, true);
        stats.assert_skipped(&[(Source::Codex, SkippedReason::IncompleteEnumeration, 2)]);
        assert_eq!(conn.strings(SESSION_IDS), before);
    }
}

#[test]
fn a_rewritten_archive_log_can_replace_only_the_session_it_still_owns() {
    let new_body = rollout_body(2, "renamed");
    let inherited = (1, "live", Some("inherited question"));
    let renamed = (2, "archive", Some("renamed question"));
    let empty = (1, "archive", None);
    struct Case<'a> {
        has_heir: bool,
        body: &'a str,
        updated: usize,
        empty_files: usize,
        owners: &'a [(u8, &'a str, Option<&'a str>)],
    }
    for case in [
        Case {
            has_heir: false,
            body: &new_body,
            updated: 1,
            empty_files: 0,
            owners: &[renamed],
        },
        Case {
            has_heir: true,
            body: &new_body,
            updated: 2,
            empty_files: 0,
            owners: &[inherited, renamed],
        },
        Case {
            has_heir: false,
            body: ROLLOUT_META,
            updated: 1,
            empty_files: 0,
            owners: &[empty],
        },
        Case {
            has_heir: true,
            body: ROLLOUT_META,
            updated: 1,
            empty_files: 1,
            owners: &[inherited],
        },
    ] {
        let (_dir, mut conn, opts, day) = archive_index();
        let archive = opts
            .codex_archived_dir
            .as_ref()
            .unwrap()
            .join("rollout-a.jsonl");
        let live = day.join("rollout-b.jsonl");
        fs::write(&archive, rollout_body(1, "first")).unwrap();
        opts.scan(&mut conn, true);
        if case.has_heir {
            fs::write(&live, rollout_body(1, "inherited")).unwrap();
        }
        fs::write(&archive, case.body).unwrap();

        let observer = Observer::default();
        let stats = index_from_dirs_observed(&mut conn, &opts, true, &observer).unwrap();
        assert_eq!(stats.indexed, case.updated);
        assert_eq!(
            observer.snapshot()["counts"]["files_empty"],
            case.empty_files
        );
        let expected: Vec<_> = case
            .owners
            .iter()
            .copied()
            .map(|(id, owner, question)| {
                let path = if owner == "live" { &live } else { &archive };
                serde_json::json!([rollout_id(id), path, question.as_slice()]).to_string()
            })
            .collect();
        assert_eq!(
            conn.strings(
                "SELECT json_array(s.session_id, s.file_path,
                            json(CASE WHEN m.rowid IS NULL THEN '[]' ELSE json_array(m.text) END))
                 FROM sessions s FULL JOIN messages m ON m.session_id = s.session_id
                 ORDER BY s.session_id, m.rowid"
            ),
            expected
        );
    }
}

#[test]
fn a_metadata_only_codex_rollout_migrates_its_old_id_and_clears_stale_vectors() {
    let (_dir, mut conn, opts, day) = archive_index();
    let original = day.join(ROLLOUT_NAME);
    fs::write(&original, format!("{ROLLOUT_META}\n{ROLLOUT_TURNS}")).unwrap();
    opts.scan_and_chunk(&mut conn, true);
    assert_eq!(embed_test_chunks(&mut conn), 1);

    let variant = format!("{}_{}", rollout_id(1), rollout_id(2));
    let path = day.join(format!("rollout-2026-04-27T00-00-00-{variant}.jsonl"));
    fs::rename(original, &path).unwrap();
    conn.execute(
        "UPDATE sessions SET file_path = ?",
        [path.to_str().unwrap()],
    )
    .unwrap();
    fs::write(&path, ROLLOUT_META).unwrap();

    let pass = opts.scan_and_chunk(&mut conn, true);
    assert_eq!(pass.counts["files_failed"], 0);
    assert_eq!(conn.strings(SESSION_IDS), [variant]);
    for table in ["messages", "qa_chunks", "vec_chunks"] {
        conn.assert_count(table, 0);
    }
    assert_eq!(
        opts.scan_and_chunk(&mut conn, true).counts["files_unchanged"],
        1
    );
}
