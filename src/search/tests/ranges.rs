use super::*;
use crate::db;
use crate::test_support::QueryEmbedder;

pub(super) fn record_message_ranges(conn: &Connection) {
    db::record_message_ranges(conn).unwrap();
    assert_range_lookup(conn, true);
}

#[track_caller]
fn assert_range_lookup(conn: &Connection, expected: bool) {
    let lookup = MessageSessions::load(conn).unwrap();
    assert_eq!(matches!(lookup, MessageSessions::RowidRanges(_)), expected);
}

fn run(conn: &Connection, query: &str, opts: &SearchOptions, hybrid: bool) -> SearchOutcome {
    let model = MockEmbedder::new();
    search_with_embedder(conn, query, opts, hybrid.then_some(&model as &dyn Embed)).unwrap()
}

fn seed_corpus(conn: &Connection) {
    insert_session(conn, "chunked", "claude", "/proj/a", NOW_MS);
    for (id, text, body) in [
        (
            1,
            "authentication alpha padded with many extra filler words here to lower its relevance",
            "ALPHA_CHUNK_BODY",
        ),
        (2, "authentication beta", "BETA_CHUNK_BODY"),
    ] {
        let row = conn.seed_message("chunked", "user", text);
        insert_chunk_over(conn, id, "chunked", body, row, row);
    }
    let earlier = NOW_MS - 30 * MS_PER_DAY;
    insert_session(conn, "snippet", "codex", "/proj/b", earlier);
    conn.seed_message("snippet", "user", "authentication flow discussion");
    for (sid, text) in [
        ("automated", "authentication automated run"),
        ("touched", "authentication with gateway notes"),
        ("vector", "unrelated weather topic"),
        ("vector-gateway", "weather gateway topic"),
    ] {
        insert_session(conn, sid, "claude", "/proj/a", NOW_MS);
        conn.seed_message(sid, "user", text);
    }
    mark_automated(conn, &["automated"]);
    conn.seed_session_file("touched", "/proj/a/src/lib.rs");
    insert_chunk(conn, 10, "vector", "authentication");
    insert_chunk(conn, 11, "vector-gateway", "authentication");
}

fn observe_corpus(conn: &Connection) -> [[SearchOutcome; 2]; 9] {
    use crate::commands::search::SearchArgs;
    use clap::Parser;
    use std::iter::once;

    let auth = "authentication";
    let matching = &["chunked", "snippet", "touched"][..];
    let recent = &["chunked", "touched"][..];
    let all = &["automated", "chunked", "snippet", "touched"][..];
    [
        (&[auth][..], None, matching, 1),
        (&[auth, "--include-automated"], None, all, 0),
        (&[auth, "--project", "/proj/b"], None, &["snippet"], 0),
        (&[auth, "--days", "7"], None, recent, 1),
        (&[auth, "--source", "codex"], None, &["snippet"], 0),
        (&[auth, "--file", "lib.rs"], None, &["touched"], 0),
        (&[auth, "--exclude-current"], Some("snippet"), recent, 1),
        (&[auth, "--only-current"], Some("chunked"), &["chunked"], 0),
        (
            &["authentication NOT gateway"],
            None,
            &["chunked", "snippet"],
            1,
        ),
    ]
    .map(|(args, current, expected, excluded)| {
        let args = once("search").chain(args.iter().copied());
        let (query, mut opts) = SearchArgs::try_parse_from(args)
            .unwrap()
            .into_query(current.map(str::to_owned))
            .unwrap();
        opts.now_ms = Some(NOW_MS);
        let query = query.as_deref().unwrap();
        let pair = [false, true].map(|hybrid| run(conn, query, &opts, hybrid));
        assert_eq!(sorted(ids(&pair[0].results)), expected, "{query} {opts:?}");
        assert_eq!(
            count_excluded_automated(conn, Some(query), &opts).unwrap(),
            excluded,
            "{query} {opts:?}"
        );
        pair
    })
}

#[test]
fn complete_invalid_and_legacy_ranges_preserve_search_results_and_excluded_counts() {
    let (dir, conn) = setup_test_db();
    seed_corpus(&conn);
    let baseline = observe_corpus(&conn);
    record_message_ranges(&conn);
    assert_eq!(observe_corpus(&conn), baseline);
    let [text, fused] = &baseline[0];
    assert_eq!(
        sorted(ids(&fused.results)),
        ["chunked", "snippet", "touched", "vector", "vector-gateway"]
    );
    assert_eq!(
        sorted(ids(&baseline.last().unwrap()[1].results)),
        ["chunked", "snippet", "vector"]
    );
    let excerpts = sorted(found(&text.results));
    assert!(excerpts.contains(&("chunked", "BETA_CHUNK_BODY", Some(2))));
    assert!(excerpts.contains(&("snippet", "**authentication** flow di...", None)));
    for row in [
        "(x'0102', 1, 0)",
        "(NULL, 3, 4)",
        "(CAST(x'ff' AS TEXT), 3, 4)",
        "('text-range', 'one', 'zero')",
        "('real-range', 1.5, 2.5)",
        "('real-end', 1, 2.5)",
    ] {
        conn.run(
            &format!(
                "INSERT INTO sessions (session_id, message_rowid_lo, message_rowid_hi) VALUES {row}"
            ),
            [],
        );
        let inserted = conn.last_insert_rowid();
        assert_range_lookup(&conn, false);
        assert_eq!(observe_corpus(&conn), baseline, "{row}");
        assert_eq!(
            conn.run("DELETE FROM sessions WHERE rowid=?1", [inserted]),
            1
        );
    }

    conn.drop_message_ranges();
    drop(conn);

    let (conn, _) = open_db_readonly(&dir.path().join("test.db")).unwrap();
    conn.assert_count(
        "pragma_table_info('sessions') WHERE name IN ('message_rowid_lo', 'message_rowid_hi')",
        0,
    );
    assert_range_lookup(&conn, false);
    assert_eq!(observe_corpus(&conn), baseline);
}

#[test]
fn search_uses_disjoint_range_owners_or_else_the_id_stored_on_each_message() {
    let (_dir, conn) = setup_test_db();
    let first = insert_user_session(&conn, "holder", NOW_MS, "plain words");
    let stray = insert_user_session(&conn, "writer", NOW_MS, "zebra crossing");
    conn.set_message_range("holder", Some(first), Some(stray));
    for (lo, hi, use_ranges, expected_id) in [
        (Some(1), Some(0), true, "holder"),
        (Some(stray), Some(stray), false, "writer"),
        (Some(stray), None, false, "writer"),
    ] {
        conn.set_message_range("writer", lo, hi);
        assert_range_lookup(&conn, use_ranges);
        let seen = run(&conn, "zebra", &at_now(), false);
        assert_eq!(sorted(ids(&seen.results)), [expected_id]);
    }
}

#[test]
fn a_search_reads_the_ranges_and_every_match_from_the_index_as_it_was_when_it_began() {
    let (dir, conn) = db_with_messages(&[("text-hit", "alpha notes"), ("vector", "weather topic")]);
    insert_chunk(&conn, 1, "vector", "alpha");
    record_message_ranges(&conn);
    let embedder = QueryEmbedder(|text: &str| {
        let writer = open_db(&dir.path().join("test.db")).unwrap();
        let rowid = writer.seed_message("vector", "user", "beta reference");
        writer.set_message_range("vector", Some(rowid - 1), Some(rowid));
        Ok(MockEmbedder::deterministic_vector(text))
    });

    let outcome =
        search_with_embedder(&conn, "alpha NOT beta", &at_now(), Some(&embedder)).unwrap();

    assert_eq!(
        sorted(ids(&outcome.results)),
        ["text-hit", "vector"],
        "a NOT match committed after the search began must not drop the vector-only session"
    );
    conn.assert_count("messages WHERE messages MATCH 'beta'", 1);
}

#[test]
fn malformed_message_owners_skip_positive_hits_and_leave_vector_only_not_results_intact() {
    for literal in ["42", "4.5", "x'0102'", "CAST(x'ff' AS TEXT)"] {
        let (_dir, conn) = setup_test_db();
        conn.batch(&format!(
            "INSERT INTO messages (session_id, role, text) VALUES ({literal}, 'user', 'authentication beta stray')"
        ));
        let included = SearchOptions {
            include_automated: true,
            ..at_now()
        };
        let only_bad = SearchOutcome {
            results_incomplete: true,
            ..Default::default()
        };
        assert_eq!(run(&conn, "stray", &included, false), only_bad, "{literal}");

        insert_user_session(&conn, "valid", NOW_MS, "authentication alpha");
        insert_user_session(&conn, "automated", NOW_MS, "authentication automated run");
        mark_automated(&conn, &["automated"]);
        insert_user_session(&conn, "vector", NOW_MS, "weather topic");
        insert_chunk(&conn, 1, "vector", "alpha");
        let observe = || {
            assert_eq!(run(&conn, "stray", &at_now(), false), only_bad, "{literal}");
            assert_eq!(
                count_excluded_automated(&conn, Some("authentication"), &at_now()).unwrap(),
                1
            );
            [
                ("authentication", &at_now(), false, &["valid"][..]),
                ("authentication", &included, false, &["automated", "valid"]),
                ("alpha NOT beta", &at_now(), true, &["valid", "vector"]),
            ]
            .map(|(query, options, hybrid, expected)| {
                let out = run(&conn, query, options, hybrid);
                assert_eq!(sorted(ids(&out.results)), expected, "{literal}: {query}");
                assert!(!out.vec_degraded, "{literal}: {query}");
                if !hybrid {
                    assert!(out.results_incomplete, "{literal}: {query}");
                }
                out
            })
        };
        let legacy = observe();
        record_message_ranges(&conn);
        assert_eq!(observe(), legacy, "{literal}");
    }
}
