use super::*;

#[test]
fn excerpt_prefers_a_unique_range_then_a_unique_legacy_match_then_a_snippet() {
    let (_dir, conn) = setup_test_db();
    let message = "authentication middleware configuration";
    let legacy = "authentication middleware configuration — legacy answer";
    let snippet = "**authentication** **middlew**...";
    let mut expected = Vec::new();
    for (sid, ranges, legacy_matches, excerpt) in [
        ("empty", 0, 0, snippet),
        ("legacy", 0, 1, legacy),
        ("legacy-overlap", 0, 2, snippet),
        ("range-overlap", 2, 0, snippet),
        ("range-overlap-legacy", 2, 1, legacy),
        ("ranged", 1, 1, "ranged answer"),
        ("unreadable-legacy", 0, 1, snippet),
        ("unreadable-range", 1, 1, legacy),
    ] {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS);
        let row = insert_message(&conn, sid, "user", message);
        let id = 10 * row;
        for i in 0..ranges {
            insert_chunk_over(&conn, id + i, sid, "ranged answer", row, row);
        }
        for i in 0..legacy_matches {
            insert_chunk(&conn, id + ranges + i, sid, legacy);
        }
        if legacy_matches > 0 {
            insert_chunk(&conn, id + ranges + legacy_matches, sid, "unrelated chunk");
        }
        if sid.starts_with("unreadable-") {
            conn.execute(
                "UPDATE qa_chunks SET content = CAST(content || X'FF' AS BLOB) WHERE id = ?",
                [id],
            )
            .unwrap();
        }
        expected.push((sid, excerpt, (sid == "ranged").then_some(id)));
    }
    let results = search(&conn, "authentication middleware", &at_now()).unwrap();
    assert_eq!(found_by_session(&results), expected);
}

#[test]
fn chunks_follow_the_best_text_hit_but_snippets_use_the_first_even_with_vector_hits() {
    let (_dir, conn) = setup_test_db();
    let sessions = ["ranged-a", "ranged-b", "legacy", "snippet"];
    for sid in sessions {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS);
    }
    for text in [
        "authentication earliest padded with many extra filler words to lower its rank",
        "authentication alpha",
        "authentication gamma",
    ] {
        for sid in sessions {
            let row = insert_message(&conn, sid, "user", text);
            let body = format!("{text} — {sid}");
            match sid {
                "legacy" => insert_chunk(&conn, row, sid, &body),
                "snippet" => {}
                _ => insert_chunk_over(&conn, row, sid, &body, row, row),
            }
        }
    }
    insert_user_session(&conn, "other", NOW_MS, "authentication other session");
    insert_chunk(&conn, 99, "snippet", "authentication");
    insert_chunk_over(&conn, 100, "other", "belongs to another session", 5, 6);
    for results in [
        search(&conn, "authentication", &at_now()).unwrap(),
        hybrid_search(&conn, "authentication").results,
    ] {
        assert_eq!(
            found_by_session(&results),
            [
                ("legacy", "authentication alpha — legacy", None),
                ("other", "**authentication** other s...", None),
                ("ranged-a", "authentication alpha — ranged-a", Some(5)),
                ("ranged-b", "authentication alpha — ranged-b", Some(6)),
                ("snippet", "**authentication** earlies...", None),
            ]
        );
    }
}

#[test]
fn indexed_question_and_reply_share_a_chunk_even_when_another_turn_contains_the_matched_text() {
    let (_dir, mut conn) = setup_test_db();
    insert_user_session(&conn, "s", NOW_MS, "yes");
    for (role, text) in [
        ("assistant", "a quasar outshines its galaxy"),
        ("user", "did it say yes or no"),
        ("assistant", "the other answer"),
    ] {
        insert_message(&conn, "s", role, text);
    }
    index_chunks(&mut conn).unwrap();
    for (query, body, id) in [
        ("yes", "yes\na quasar outshines its galaxy", 1),
        ("quasar", "yes\na quasar outshines its galaxy", 1),
        ("other", "did it say yes or no\nthe other answer", 2),
    ] {
        let results = search(&conn, query, &at_now()).unwrap();
        assert_eq!(found(&results), [("s", body, Some(id))], "{query}");
    }
}

#[test]
fn an_unreadable_fts_snippet_falls_back_to_a_readable_vector_chunk_or_an_empty_excerpt() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "s", "claude", "/proj", NOW_MS);
    conn.execute_batch(
        "INSERT INTO messages(session_id,role,text) VALUES ('s','user',CAST(x'ff' AS TEXT) || ' needle')",
    ).unwrap();
    insert_chunk(&conn, 7, "s", "nearest chunk");
    let text = search(&conn, "needle", &at_now()).unwrap();
    assert_eq!(found(&text), [("s", "", None)]);
    let hybrid = || hybrid_search(&conn, "needle");
    assert_eq!(found(&hybrid().results), [("s", "nearest chunk", Some(7))]);
    conn.execute("UPDATE qa_chunks SET content = '' WHERE id = 7", [])
        .unwrap();
    assert_eq!(found(&hybrid().results), [("s", "", Some(7))]);
    conn.execute("UPDATE qa_chunks SET content = x'ff' WHERE id = 7", [])
        .unwrap();
    let unreadable = hybrid();
    assert_eq!(found(&unreadable.results), [("s", "", None)]);
    assert!(!unreadable.results_incomplete && !unreadable.vec_degraded);
}
