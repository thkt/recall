use super::*;
use crate::embedding::EMBEDDING_DIMS;

#[test]
fn combined_filters_apply_to_keyword_vector_and_file_results() {
    let (_dir, conn) = setup_test_db();
    for (chunk, (id, project, days, source, file)) in [
        ("keep", "/PrOj/app", 7, "claude", "/src/shared.rs"),
        ("project", "/else", 0, "claude", "/src/shared.rs"),
        ("old", "/proj", 8, "claude", "/src/shared.rs"),
        ("source", "/proj", 0, "codex", "/src/shared.rs"),
        ("file", "/proj", 0, "claude", "/src/other.rs"),
        ("current", "/proj", 0, "claude", "/src/shared.rs"),
        ("automated", "/proj", 0, "claude", "/src/shared.rs"),
    ]
    .into_iter()
    .enumerate()
    {
        insert_session(&conn, id, source, project, NOW_MS - days * MS_PER_DAY);
        conn.seed_message(id, "user", "authentication");
        insert_chunk(&conn, chunk as i64 + 1, id, "vectoronly");
        conn.seed_session_file(id, file);
        conn.seed_session_file(id, "/all.rs");
    }
    mark_automated(&conn, &["automated"]);
    let baseline = SearchOptions {
        file: Some("/all.rs".into()),
        include_automated: true,
        ..at_now()
    };
    let embedder = MockEmbedder::new();
    let check = |opts: &SearchOptions, expected: &[&str], excluded: usize| {
        for (query, model) in [
            (Some("authentication"), None),
            (Some("vectoronly"), Some(&embedder as &dyn Embed)),
            (None, None),
        ] {
            let outcome = search_with_embedder(&conn, query, opts, model).unwrap();
            assert!(!outcome.vec_degraded && !outcome.results_incomplete);
            assert_eq!(sorted(ids(&outcome.results)), expected, "query={query:?}");
            if model.is_none() {
                assert_eq!(outcome.excluded_automated, excluded);
            }
        }
    };
    type SetFilter = fn(&mut SearchOptions);
    let filters: [(&str, SetFilter); 6] = [
        ("project", |o| o.project = Some("/proj".into())),
        ("file", |o| o.file = Some("shared.rs".into())),
        ("old", |o| o.days = Some(7)),
        ("source", |o| o.source = Some(Source::Claude)),
        ("current", |o| {
            o.current = CurrentSession::Exclude("current".into())
        }),
        ("automated", |o| o.include_automated = false),
    ];
    assert!(search(&conn, "vectoronly", &baseline).unwrap().is_empty());
    for mask in 0..(1 << filters.len()) {
        let mut opts = baseline.clone();
        let mut wanted = vec!["keep"];
        for (bit, (excluded, apply)) in filters.iter().enumerate() {
            if mask & (1 << bit) == 0 {
                wanted.push(excluded);
            } else {
                apply(&mut opts);
            }
        }
        wanted.sort_unstable();
        check(&opts, &wanted, usize::from(!opts.include_automated));
        if wanted == ["keep"] {
            opts.current = CurrentSession::Only("current".into());
            check(&opts, &["current"], 0);
        }
    }
    conn.batch("UPDATE messages SET text='weather' WHERE session_id IN ('current', 'old')");
    mark_automated(&conn, &["current", "file"]);
    let hybrid = search_with_embedder(&conn, "authentication", &baseline, Some(&embedder)).unwrap();
    assert!(ids(&hybrid.results).contains(&"current"));
    for (query, file, count) in [
        (Some("authentication"), None, 2),
        (Some("authentication"), Some("shared.rs"), 1),
        (None, Some("shared.rs"), 2),
        (None, Some("other.rs"), 1),
        (None, None, 0),
        (Some("!!"), None, 0),
    ] {
        let opts = SearchOptions {
            file: file.map(str::to_owned),
            ..at_now()
        };
        assert_eq!(
            search_with_embedder(&conn, query, &opts, None)
                .unwrap()
                .excluded_automated,
            count,
            "{query:?}, {file:?}"
        );
    }
}

#[test]
fn project_prefix_and_file_path_match_literally_within_the_text_hits() {
    let (_dir, conn) = setup_test_db();
    for (id, project, path, text) in [
        ("hit", "%project", "/src/a_b.rs", "authentication"),
        ("no-text", "%project", "/src/a_b.rs", "weather"),
        ("exact", "/other", "a_b.rs", "authentication"),
        ("wildcard", "/other", "/src/aXb.rs", "authentication"),
        ("partial", "/other", "/src/data_b.rs", "authentication"),
        ("backslash", "/other", r"/src/a\b.rs", "authentication"),
        ("plain", "/other", "/src/ab.rs", "authentication"),
        ("percent", "/other", "/src/a%b.rs", "authentication"),
    ] {
        insert_session(&conn, id, "claude", project, NOW_MS);
        conn.seed_message(id, "user", text);
        conn.seed_session_file(id, path);
    }
    for (project, file, expected) in [
        (Some("%"), None, &["hit"][..]),
        (None, Some("/src/a_b.rs"), &["hit"]),
        (None, Some("a_b.rs"), &["exact", "hit"]),
        (None, Some("A_B.RS"), &["hit"]),
        (None, Some(r"a\b.rs"), &["backslash"]),
        (None, Some("a%b.rs"), &["percent"]),
    ] {
        let opts = SearchOptions {
            project: project.map(str::to_owned),
            file: file.map(str::to_owned),
            ..at_now()
        };
        let results = search(&conn, "authentication", &opts).unwrap();
        assert_eq!(
            sorted(ids(&results)),
            expected,
            "project={project:?} file={file:?}"
        );
    }
}

#[test]
fn file_listing_fills_the_limit_in_timestamp_order_and_reports_skipped_sources() {
    let (_dir, conn) = setup_test_db();
    for (id, time, file) in [
        ("old", 1000, "shared.rs"),
        ("mid", 2000, "shared.rs"),
        ("new", 3000, "shared.rs"),
        ("decoy", 4000, "other.rs"),
    ] {
        insert_user_session(&conn, id, time, "searchable text");
        conn.seed_session_file(id, file);
    }
    let check = |limit, expected: &[&str], incomplete| {
        let opts = SearchOptions {
            file: Some("shared.rs".into()),
            limit,
            ..at_now()
        };
        let (outcome, warnings) =
            capture_warnings(|| search_with_embedder(&conn, None, &opts, None).unwrap());
        assert_eq!(
            warnings.contains("rows dropped in --file list"),
            incomplete,
            "{warnings}"
        );
        assert_outcome(&outcome, expected, (false, incomplete));
        for hit in outcome.results {
            assert!(hit.excerpt.is_empty() && hit.chunk_id.is_none());
        }
    };
    let set_new_session = |source: Option<&str>, timestamp: i64| {
        conn.run(
            "UPDATE sessions SET source=?1, timestamp=?2 WHERE session_id='new'",
            rusqlite::params![source, timestamp],
        );
    };
    set_new_session(Some("claude"), 3000);
    check(10, &["new", "mid", "old"], false);
    set_new_session(Some("claude"), 2000);
    check(10, &["mid", "new", "old"], false);
    for unreadable in [None, Some("unknown")] {
        set_new_session(unreadable, 500);
        check(10, &["mid", "old"], true);
    }
    set_new_session(None, 3000);
    check(1, &["mid"], true);
    set_new_session(None, 500);
    check(1, &["mid"], false);
    conn.batch("UPDATE sessions SET source='claude', timestamp=1000");
    for id in ["b-undated", "a-undated"] {
        insert_session(&conn, id, "claude", "/proj", None);
        conn.seed_session_file(id, "/proj/src/shared.rs");
    }
    check(4, &["mid", "new", "old", "a-undated"], false);
}

#[test]
fn file_on_an_index_without_scanned_files_asks_to_run_recall_index() {
    let (_dir, conn) = setup_test_db();
    conn.batch("DROP TABLE session_files;");
    let opts = SearchOptions {
        file: Some("/proj/a.rs".into()),
        ..at_now()
    };
    for query in [None, Some("auth")] {
        let err =
            search_with_embedder(&conn, query, &opts, None).expect_err("missing session_files");
        assert_eq!(
            err.to_string(),
            "`--file` needs the scanned-files index; run `recall index` once to record it."
        );
    }
}

#[test]
fn overflowing_duration_preserves_the_exact_inclusive_cutoff() {
    let (_dir, conn) = setup_test_db();
    let cutoff = -9_223_370_286_915_200_000_i64;
    for (id, ts) in [
        ("before", cutoff - 1),
        ("on", cutoff),
        ("after", cutoff + 1),
        ("minimum", i64::MIN),
    ] {
        insert_user_session(&conn, id, ts, "needle");
    }
    for (days, expected) in [
        (106_751_991_168, &["after", "on"][..]),
        (i64::MAX, &["after", "before", "minimum", "on"][..]),
    ] {
        let options = SearchOptions {
            days: Some(days),
            ..at_now()
        };
        assert_eq!(
            sorted(ids(&search(&conn, "needle", &options).unwrap())),
            expected
        );
    }
}

#[test]
fn duplicate_metadata_counts_each_keyword_row_but_displays_the_owner_once() {
    let (_dir, conn) =
        db_with_messages(&[("shared", "authentication"), ("other", "authentication")]);
    conn.batch(
        "CREATE TABLE duplicate AS SELECT * FROM sessions;
                DROP TABLE sessions; ALTER TABLE duplicate RENAME TO sessions;
                INSERT INTO sessions SELECT * FROM sessions WHERE session_id='shared';
                UPDATE sessions SET session_type='automated' WHERE rowid=last_insert_rowid();",
    );
    let q = "authentication";
    assert_eq!(
        search_with_embedder(&conn, Some(q), &at_now(), None)
            .unwrap()
            .excluded_automated,
        1
    );
    let keyword = search_with_embedder(&conn, q, &at_now(), None).unwrap();
    assert_outcome(&keyword, &["other", "shared"], INCOMPLETE);
    insert_chunk(&conn, 1, "other", q);
    insert_chunk(&conn, 2, "shared", q);
    assert_outcome(&hybrid_search(&conn, q), &["shared", "other"], COMPLETE);
}

#[test]
fn semantic_search_filters_before_the_cutoff_and_expands_repeated_candidates() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "noise", "codex", "/other", NOW_MS);
    insert_session(&conn, "target", "claude", "/project", NOW_MS);
    for i in 1..=VEC_CANDIDATE_COUNT {
        insert_chunk(&conn, i as i64, "noise", "refund");
    }
    insert_chunk(
        &conn,
        1 + SQLITE_VEC_VEC0_K_MAX as i64,
        "target",
        "reimbursement",
    );
    let model = MockEmbedder::new();
    let check = |opts: SearchOptions, expected: &[&str]| {
        let out = search_with_embedder(&conn, "refund", &opts, Some(&model)).unwrap();
        assert_outcome(&out, expected, (false, false));
        assert_eq!(out.results.last().unwrap().excerpt, "reimbursement");
    };
    check(at_now(), &["noise", "target"]);
    let tx = conn.unchecked_transaction().unwrap();
    for i in VEC_CANDIDATE_COUNT + 1..=SQLITE_VEC_VEC0_K_MAX {
        insert_chunk(&tx, i as i64, "noise", "refund");
    }
    tx.commit().unwrap();
    check(
        SearchOptions {
            project: Some("/project".into()),
            ..at_now()
        },
        &["target"],
    );
    mark_automated(&conn, &["noise"]);
    check(at_now(), &["target"]);
}

#[test]
fn vector_candidates_are_chosen_without_reading_chunk_rows() {
    let (_dir, conn) = setup_test_db();
    for opts in [
        at_now(),
        SearchOptions {
            include_automated: true,
            ..at_now()
        },
        SearchOptions {
            days: Some(7),
            source: Some(Source::Codex),
            file: Some("main.rs".into()),
            current: CurrentSession::Exclude("current".into()),
            ..at_now()
        },
    ] {
        let query = nearest_chunks_query(&opts, vec![0.0; EMBEDDING_DIMS], NOW_MS);
        let limit = 1.into();
        let plan = conn.query_plan(
            &query.sql,
            rusqlite::params_from_iter(query.params.iter().chain([&limit])),
        );
        assert!(
            plan.iter()
                .any(|step| step.contains("qa_chunks USING COVERING INDEX idx_qa_chunks_embedded")),
            "{opts:?}: {plan:?}"
        );
    }
}
