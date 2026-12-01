use super::*;
use crate::fts_query::SanitizeError;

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
        insert_message(&conn, id, "user", "authentication");
        insert_chunk(&conn, chunk as i64 + 1, id, "vectoronly");
        seed_session_file(&conn, id, file);
        seed_session_file(&conn, id, "/all.rs");
    }
    set_session_type(&conn, "automated", "automated");
    let baseline = SearchOptions {
        file: Some("/all.rs".into()),
        include_automated: true,
        ..at_now()
    };
    let embedder = MockEmbedder::new();
    let all_ids = [
        "automated",
        "current",
        "file",
        "keep",
        "old",
        "project",
        "source",
    ];
    let check = |opts: &SearchOptions, expected: &[&str]| {
        for (query, model) in [
            (Some("authentication"), None),
            (Some("vectoronly"), Some(&embedder as &dyn Embed)),
            (None, None),
        ] {
            let outcome = search_with_embedder(&conn, query, opts, model).unwrap();
            assert!(!outcome.vec_degraded && !outcome.results_incomplete);
            let mut actual = ids(&outcome.results);
            actual.sort_unstable();
            assert_eq!(actual, expected, "query={query:?}");
        }
    };
    check(&baseline, &all_ids);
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
    let mut filtered = baseline.clone();
    for (excluded, apply) in filters {
        let mut single = baseline.clone();
        apply(&mut single);
        let wanted: Vec<_> = all_ids
            .iter()
            .copied()
            .filter(|id| *id != excluded)
            .collect();
        check(&single, &wanted);
        apply(&mut filtered);
    }
    let inclusive = SearchOptions {
        include_automated: true,
        ..filtered.clone()
    };
    let only_current = SearchOptions {
        current: CurrentSession::Only("current".into()),
        ..filtered.clone()
    };
    check(&filtered, &["keep"]);
    check(&inclusive, &["automated", "keep"]);
    check(&only_current, &["current"]);
    assert!(search(&conn, "vectoronly", &baseline).unwrap().is_empty());
    for (opts, expected) in [(&filtered, 1), (&inclusive, 0), (&only_current, 0)] {
        for query in [Some("authentication"), None] {
            assert_eq!(
                count_excluded_automated(&conn, query, opts).unwrap(),
                expected
            );
        }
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
        insert_message(&conn, id, "user", text);
        seed_session_file(&conn, id, path);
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
        let mut actual = ids(&results);
        actual.sort_unstable();
        assert_eq!(actual, expected, "project={project:?} file={file:?}");
    }
}

#[test]
fn excluded_automated_sessions_are_counted_by_text_or_file() {
    let (_dir, conn) = setup_test_db();
    for (id, text, file, automated) in [
        ("both", "authentication", "a.rs", true),
        ("vector-only", "weather", "a.rs", true),
        ("other-file", "authentication", "b.rs", true),
        ("human", "authentication", "a.rs", false),
        ("other-human", "weather", "a.rs", false),
    ] {
        insert_user_session(&conn, id, NOW_MS, text);
        seed_session_file(&conn, id, file);
        if automated {
            set_session_type(&conn, id, "automated");
        }
    }
    insert_chunk(&conn, 1, "vector-only", "authentication");
    let all = SearchOptions {
        include_automated: true,
        ..at_now()
    };
    let hybrid = search_with_embedder(
        &conn,
        Some("authentication"),
        &all,
        Some(&MockEmbedder::new()),
    )
    .unwrap();
    assert!(ids(&hybrid.results).contains(&"vector-only"));
    for (query, file, count) in [
        (Some("authentication"), None, 2),
        (Some("authentication"), Some("a.rs"), 1),
        (None, Some("a.rs"), 2),
        (None, Some("b.rs"), 1),
        (None, None, 0),
        (Some("!!"), None, 0),
    ] {
        let opts = SearchOptions {
            file: file.map(str::to_owned),
            ..at_now()
        };
        assert_eq!(
            count_excluded_automated(&conn, query, &opts).unwrap(),
            count,
            "{query:?}, {file:?}"
        );
    }
}

#[test]
fn excluded_automated_count_reports_a_broken_vocab_table_as_an_error() {
    let (_dir, conn) = setup_test_db();
    conn.execute_batch("DROP TABLE messages_vocab; CREATE TABLE messages_vocab (term TEXT);")
        .unwrap();

    let err = count_excluded_automated(&conn, Some("ab"), &SearchOptions::default()).unwrap_err();

    assert!(
        matches!(
            err.downcast_ref::<SanitizeError>(),
            Some(SanitizeError::VocabLookupFailed(_))
        ),
        "a vocab table without the cnt column must surface as a vocab lookup failure, got {err:?}"
    );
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
        seed_session_file(&conn, id, file);
    }
    for (source, time, limit, expected, incomplete) in [
        (Some("claude"), 3000, 10, &["new", "mid", "old"][..], false),
        (Some("claude"), 2000, 10, &["mid", "new", "old"], false),
        (None, 500, 10, &["mid", "old"], true),
        (Some("unknown"), 500, 10, &["mid", "old"], true),
        (None, 3000, 1, &["mid"], true),
        (None, 500, 1, &["mid"], false),
    ] {
        conn.execute(
            "UPDATE sessions SET source=?1, timestamp=?2 WHERE session_id='new'",
            rusqlite::params![source, time],
        )
        .unwrap();
        let opts = SearchOptions {
            file: Some("shared.rs".into()),
            limit,
            ..at_now()
        };
        let outcome = search_with_embedder(&conn, None, &opts, None).unwrap();
        let expected: Vec<_> = expected.iter().map(|id| (*id, "", None)).collect();
        assert_eq!(found(&outcome.results), expected);
        assert_eq!(
            outcome.results_incomplete, incomplete,
            "{source:?} at {time}, limit={limit}"
        );
    }
}

#[test]
fn file_on_an_index_without_scanned_files_asks_to_run_recall_index() {
    let (_dir, conn) = setup_test_db();
    conn.execute_batch("DROP TABLE session_files;").unwrap();
    let opts = SearchOptions {
        file: Some("/proj/a.rs".into()),
        ..at_now()
    };
    for query in [None, Some("auth")] {
        let err = search_with_embedder(&conn, query, &opts, None)
            .err()
            .expect("missing session_files");
        assert_eq!(
            err.to_string(),
            "`--file` needs the scanned-files index; run `recall index` once to record it."
        );
    }
}
