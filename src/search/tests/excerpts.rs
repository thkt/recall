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
        if sid == "unreadable-range" {
            conn.execute("UPDATE qa_chunks SET content = X'FF' WHERE id = ?", [id])
                .unwrap();
        }
        expected.push((sid, excerpt, (sid == "ranged").then_some(id)));
    }
    let results = search(&conn, "authentication middleware", &at_now()).unwrap();
    assert_eq!(found_by_session(&results), expected);
}

#[test]
fn each_session_uses_its_best_matching_message_breaking_ties_by_earliest_row() {
    let (_dir, conn) = setup_test_db();
    let sessions = ["ranged-a", "ranged-b", "legacy"];
    for (offset, sid) in (0..).zip(sessions) {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS - offset * MS_PER_DAY);
    }
    let mut id = 0;
    for text in [
        "authentication padded with extra filler words to lower rank",
        "authentication alpha",
        "authentication gamma",
    ] {
        for sid in sessions {
            id += 1;
            let row = insert_message(&conn, sid, "user", text);
            let body = format!("{text} — {sid}");
            if sid == "legacy" {
                insert_chunk(&conn, id, sid, &body);
            } else {
                insert_chunk_over(&conn, id, sid, &body, row, row);
            }
        }
    }
    let results = search(&conn, "authentication", &at_now()).unwrap();
    assert_eq!(
        found(&results),
        [
            ("ranged-a", "authentication alpha — ranged-a", Some(4)),
            ("ranged-b", "authentication alpha — ranged-b", Some(5)),
            ("legacy", "authentication alpha — legacy", None),
        ]
    );
}

#[test]
fn a_message_range_picks_the_owning_chunk_when_its_text_is_in_several() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "s1", "claude", "/proj", 1709251200000);
    let yes = insert_message(&conn, "s1", "user", "yes");
    let other = insert_message(&conn, "s1", "user", "did it say yes or no");
    insert_chunk_over(
        &conn,
        1,
        "s1",
        "yes — OWNER_BODY confirming the deploy",
        yes,
        yes,
    );
    insert_chunk_over(
        &conn,
        2,
        "s1",
        "did it say yes or no — COLLIDER_BODY",
        other,
        other,
    );

    let results = search(&conn, "yes", &SearchOptions::default()).unwrap();

    assert_eq!(
        found(&results),
        [("s1", "yes — OWNER_BODY confirming the deploy", Some(1))]
    );
}

#[test]
fn an_assistant_reply_at_the_end_of_a_range_shows_the_whole_chunk() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "s1", "claude", "/proj", 1709251200000);
    let question = insert_message(&conn, "s1", "user", "what is the brightest object");
    let reply = insert_message(&conn, "s1", "assistant", "a quasar outshines its galaxy");
    insert_chunk_over(
        &conn,
        1,
        "s1",
        "what is the brightest object\na quasar outshines its galaxy — QUASAR_BODY",
        question,
        reply,
    );

    let results = search(&conn, "quasar", &SearchOptions::default()).unwrap();

    assert_eq!(
        found(&results),
        [(
            "s1",
            "what is the brightest object\na quasar outshines its galaxy — QUASAR_BODY",
            Some(1)
        )]
    );
}

#[test]
fn chunks_built_by_the_indexer_show_the_question_and_reply() {
    let (_dir, mut conn) = setup_test_db();
    insert_user_session(&conn, "s1", 1709251200000, "define perihelion precisely");
    insert_message(
        &conn,
        "s1",
        "assistant",
        "the closest orbital point — APSIS_REPLY_BODY",
    );
    index_chunks(&mut conn).unwrap();

    let results = search(&conn, "perihelion", &SearchOptions::default()).unwrap();

    assert_eq!(
        found(&results),
        [(
            "s1",
            "define perihelion precisely\nthe closest orbital point — APSIS_REPLY_BODY",
            Some(1)
        )]
    );
}

#[test]
fn snippet_fallback_comes_from_the_first_matching_message_of_the_session() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "s1", "claude", "/proj", 1709251200000);
    insert_user_session(&conn, "s2", 1709251200000, "authentication other session");
    insert_message(
        &conn,
        "s1",
        "user",
        "authentication earliest padded with many extra filler words to lower its rank",
    );
    insert_message(&conn, "s1", "user", "authentication later");

    let results = search(&conn, "authentication", &SearchOptions::default()).unwrap();

    assert_eq!(
        found(&results),
        [
            ("s1", "**authentication** earlies...", None),
            ("s2", "**authentication** other s...", None),
        ]
    );
}

#[test]
fn a_text_match_supplies_the_excerpt_when_the_vector_leg_also_finds_the_session() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", NOW_MS, "authentication flow discussion");
    insert_chunk(&conn, 1, "s1", "authentication");

    let results = hybrid_search(&conn, "authentication").results;

    assert_eq!(
        found(&results),
        [("s1", "**authentication** flow di...", None)]
    );
}
