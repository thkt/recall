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
    let filtered = SearchOptions {
        project: Some("/proj".into()),
        days: Some(7),
        source: Some(Source::Claude),
        file: Some("shared.rs".into()),
        current: CurrentSession::Exclude("current".into()),
        ..at_now()
    };
    let inclusive = SearchOptions {
        include_automated: true,
        ..filtered.clone()
    };
    let only_current = SearchOptions {
        current: CurrentSession::Only("current".into()),
        ..filtered.clone()
    };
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
    check(&filtered, &["keep"]);
    check(&inclusive, &["automated", "keep"]);
    check(&only_current, &["current"]);
    for (excluded, opts) in [
        (
            "project",
            SearchOptions {
                project: filtered.project.clone(),
                ..baseline.clone()
            },
        ),
        (
            "file",
            SearchOptions {
                file: filtered.file.clone(),
                ..baseline.clone()
            },
        ),
        (
            "old",
            SearchOptions {
                days: filtered.days,
                ..baseline.clone()
            },
        ),
        (
            "source",
            SearchOptions {
                source: filtered.source,
                ..baseline.clone()
            },
        ),
        (
            "current",
            SearchOptions {
                current: filtered.current.clone(),
                ..baseline.clone()
            },
        ),
        (
            "automated",
            SearchOptions {
                include_automated: false,
                ..baseline.clone()
            },
        ),
    ] {
        let wanted: Vec<_> = all_ids
            .iter()
            .copied()
            .filter(|id| *id != excluded)
            .collect();
        check(&opts, &wanted);
    }
    assert!(search(&conn, "vectoronly", &baseline).unwrap().is_empty());
    for query in [Some("authentication"), None] {
        assert_eq!(
            count_excluded_automated(&conn, query, &filtered).unwrap(),
            1
        );
        assert_eq!(
            count_excluded_automated(&conn, query, &inclusive).unwrap(),
            0
        );
        assert_eq!(
            count_excluded_automated(&conn, query, &only_current).unwrap(),
            0
        );
    }
}

#[test]
fn a_percent_sign_in_the_project_filter_is_matched_literally() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "s1", "claude", "/home/me/proj-a", 1709251200000);
    insert_message(&conn, "s1", "user", "wildcard test content");
    insert_session(&conn, "s2", "claude", "/other/path", 1709251200000);
    insert_message(&conn, "s2", "user", "wildcard test content");

    let results = search(
        &conn,
        "wildcard",
        &SearchOptions {
            project: Some("%".to_owned()),
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(ids(&results), NONE);
}

#[test]
fn a_query_with_file_returns_only_sessions_matching_both() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", 1709251200000, "authentication token rotation");
    seed_session_file(&conn, "s1", "/proj/auth.rs");
    insert_user_session(&conn, "s2", 1709251200000, "unrelated weather notes");
    seed_session_file(&conn, "s2", "/proj/auth.rs");
    insert_user_session(&conn, "s3", 1709251200000, "authentication token rotation");
    seed_session_file(&conn, "s3", "/proj/unrelated.rs");

    let results = search(
        &conn,
        "authentication",
        &SearchOptions {
            file: Some("/proj/auth.rs".to_owned()),
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(ids(&results), ["s1"]);
}

#[test]
fn file_matches_a_path_suffix_and_treats_underscore_literally() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "hit", 1709251200000, "authentication token rotation");
    seed_session_file(&conn, "hit", "/home/me/proj/src/a_b.rs");
    insert_user_session(
        &conn,
        "decoy",
        1709251200000,
        "authentication token rotation",
    );
    seed_session_file(&conn, "decoy", "/home/me/proj/src/aXb.rs");

    let results = search(
        &conn,
        "authentication",
        &SearchOptions {
            file: Some("a_b.rs".to_owned()),
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(ids(&results), ["hit"]);
}

#[test]
fn excluded_automated_count_leaves_out_an_automated_session_only_the_vector_search_finds() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "auto-text", "claude", "/proj", NOW_MS);
    set_session_type(&conn, "auto-text", "automated");
    insert_message(&conn, "auto-text", "user", "authentication flow");
    insert_session(&conn, "auto-vector", "claude", "/proj", NOW_MS);
    set_session_type(&conn, "auto-vector", "automated");
    insert_message(&conn, "auto-vector", "user", "unrelated weather topic");
    insert_chunk(&conn, 1, "auto-vector", "authentication");

    let count = count_excluded_automated(&conn, Some("authentication"), &at_now()).unwrap();

    assert_eq!(
        count, 1,
        "the count can fall short of the hybrid results, but never includes a session the text search does not match"
    );
}

#[test]
fn excluded_automated_count_follows_the_file_filter_without_a_query() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "auto-a", "claude", "/proj", 1709251200000);
    set_session_type(&conn, "auto-a", "automated");
    seed_session_file(&conn, "auto-a", "/proj/src/a.rs");
    insert_session(&conn, "auto-b", "claude", "/proj", 1709251200000);
    set_session_type(&conn, "auto-b", "automated");
    seed_session_file(&conn, "auto-b", "/proj/src/b.rs");
    insert_session(&conn, "human-a", "claude", "/proj", 1709251200000);
    seed_session_file(&conn, "human-a", "/proj/src/a.rs");
    insert_session(&conn, "human-a2", "claude", "/proj", 1709251200000);
    seed_session_file(&conn, "human-a2", "/proj/src/a.rs");
    let opts = SearchOptions {
        file: Some("a.rs".to_owned()),
        ..SearchOptions::default()
    };

    let count = count_excluded_automated(&conn, None, &opts).unwrap();

    assert_eq!(
        count, 1,
        "only auto-a is an automated session that touched a.rs"
    );
}

#[test]
fn excluded_count_is_zero_without_a_match_expression_or_file() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "auto", NOW_MS, "authentication");
    set_session_type(&conn, "auto", "automated");
    for query in [None, Some("!!")] {
        assert_eq!(
            count_excluded_automated(&conn, query, &at_now()).unwrap(),
            0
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
fn file_without_a_query_lists_its_sessions_newest_first_without_excerpts() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "same_old", 1000, "alpha notes");
    seed_session_file(&conn, "same_old", "/proj/shared.rs");
    insert_user_session(&conn, "same_new", 3000, "beta notes");
    seed_session_file(&conn, "same_new", "/proj/shared.rs");
    insert_user_session(&conn, "same_mid", 2000, "gamma notes");
    seed_session_file(&conn, "same_mid", "/proj/shared.rs");
    insert_user_session(&conn, "decoy", 4000, "delta notes");
    seed_session_file(&conn, "decoy", "/proj/unrelated.rs");

    let outcome = search_with_embedder(
        &conn,
        None,
        &SearchOptions {
            file: Some("/proj/shared.rs".to_owned()),
            ..at_now()
        },
        None,
    )
    .unwrap();

    assert_eq!(
        found(&outcome.results),
        [
            ("same_new", "", None),
            ("same_mid", "", None),
            ("same_old", "", None),
        ]
    );
    assert!(!outcome.results_incomplete);
}

#[test]
fn file_listing_skips_unreadable_sources_and_fills_the_limit() {
    let (_dir, conn) = setup_test_db();
    for sid in ["ok", "bad"] {
        insert_session(&conn, sid, "claude", "/proj", 2000);
        seed_session_file(&conn, sid, "/proj/shared.rs");
    }
    for (source, timestamp, limit) in [
        (None, 1000, 10),
        (Some("unknown"), 1000, 10),
        (None, 3000, 1),
    ] {
        conn.execute(
            "UPDATE sessions SET source=?1, timestamp=?2 WHERE session_id='bad'",
            rusqlite::params![source, timestamp],
        )
        .unwrap();
        let opts = SearchOptions {
            file: Some("/proj/shared.rs".into()),
            limit,
            ..at_now()
        };
        let outcome = search_with_embedder(&conn, None, &opts, None).unwrap();
        assert_eq!(ids(&outcome.results), ["ok"]);
        assert!(outcome.results_incomplete, "{source:?} at {timestamp}");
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
