use super::*;
use crate::test_support::QueryEmbedder;

fn run(conn: &Connection, query: &str, opts: &SearchOptions, hybrid: bool) -> SearchOutcome {
    let model = MockEmbedder::new();
    search_with_embedder(conn, query, opts, hybrid.then_some(&model as &dyn Embed)).unwrap()
}

#[test]
fn the_message_owns_each_hit_even_if_ranges_are_stale_invalid_or_null() {
    let (dir, conn) = db_with_messages(&[
        ("holder", "plain words"),
        ("writer", "zebra crossing"),
        ("auto", "zebra"),
        ("vector", "weather topic"),
    ]);
    mark_automated(&conn, &["auto"]);
    insert_chunk(&conn, 1, "vector", "zebra");
    let check = |conn: &Connection| {
        for query in ["zebra", "ze", "zebra NOT plain"] {
            let out = run(conn, query, &at_now(), false);
            assert_eq!(ids(&out.results), ["writer"]);
            assert_eq!(out.excluded_automated, 1);
            assert!(!out.results_incomplete);
        }
        let fused = hybrid_search(conn, "zebra");
        assert_eq!(sorted(ids(&fused.results)), ["vector", "writer"]);
        assert_eq!(fused.excluded_automated, 1);
    };
    check(&conn);
    conn.set_message_range("writer", Some(2), Some(2));
    check(&conn);
    conn.set_message_range("holder", Some(1), Some(2));
    for (lo, hi) in [(Some(1), Some(0)), (Some(2), Some(2)), (Some(2), None)] {
        conn.set_message_range("writer", lo, hi);
        check(&conn);
    }
    conn.batch("UPDATE sessions SET message_rowid_lo='invalid', message_rowid_hi=2.5");
    check(&conn);
    drop(conn);
    let (readonly, _) = open_db_readonly(&dir.path().join("test.db")).unwrap();
    check(&readonly);
}

#[test]
fn a_search_reads_text_and_vectors_from_the_same_snapshot() {
    let (dir, conn) = db_with_messages(&[("text-hit", "alpha notes"), ("vector", "weather topic")]);
    insert_chunk(&conn, 1, "vector", "alpha");
    conn.set_message_range("vector", Some(2), Some(2));
    let embedder = QueryEmbedder(|text: &str| {
        let writer = open_db(&dir.path().join("test.db")).unwrap();
        writer.run("DELETE FROM qa_chunks WHERE id=1", []);
        let rowid = writer.seed_message("vector", "user", "beta reference");
        writer.set_message_range("vector", Some(rowid - 1), Some(rowid));
        Ok(MockEmbedder::deterministic_vector(text))
    });

    let outcome = search_with_embedder(&conn, "alpha", &at_now(), Some(&embedder)).unwrap();

    assert_eq!(
        sorted(ids(&outcome.results)),
        ["text-hit", "vector"],
        "a later deletion must not drop the vector-only session"
    );
    conn.assert_count("messages WHERE messages MATCH 'beta'", 1);
}

#[test]
fn malformed_message_owners_skip_positive_hits_and_leave_vector_only_results_intact() {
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
                search_with_embedder(&conn, Some("authentication"), &at_now(), None)
                    .unwrap()
                    .excluded_automated,
                1
            );
            [
                ("authentication", &at_now(), false, &["valid"][..]),
                ("authentication", &included, false, &["automated", "valid"]),
                ("alpha", &at_now(), true, &["valid", "vector"]),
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
        let unbounded = observe();
        conn.set_message_range("valid", Some(2), Some(2));
        assert_eq!(observe(), unbounded, "{literal}");
    }
}
