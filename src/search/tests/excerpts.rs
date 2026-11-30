use super::*;

// A stored range can identify a chunk for inspection. A legacy text match can only supply its body.
#[test]
fn excerpt_follows_chunk_ownership_and_falls_back_on_ambiguity() {
    let (_dir, conn) = setup_test_db();
    let message = "authentication middleware configuration";
    let body = "authentication middleware configuration — full answer";
    for sid in [
        "no-chunk",
        "legacy",
        "legacy-overlap",
        "ranged",
        "range-overlap",
    ] {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS);
        let row = insert_message(&conn, sid, "user", message);
        match sid {
            "legacy" => {
                insert_chunk(&conn, 1, sid, body);
                insert_chunk(&conn, 2, sid, "unrelated chunk");
            }
            "legacy-overlap" => {
                insert_chunk(&conn, 3, sid, body);
                insert_chunk(&conn, 4, sid, body);
            }
            "ranged" => insert_chunk_over(&conn, 5, sid, body, row, row),
            "range-overlap" => {
                insert_chunk_over(&conn, 6, sid, body, row, row);
                insert_chunk_over(&conn, 7, sid, body, row, row);
            }
            _ => {}
        }
    }
    let results = search(&conn, "authentication middleware", &at_now()).unwrap();
    let snippet = "**authentication** **middlew**...";
    assert_eq!(
        found_by_session(&results),
        [
            ("legacy", body, None),
            ("legacy-overlap", snippet, None),
            ("no-chunk", snippet, None),
            ("range-overlap", snippet, None),
            ("ranged", body, Some(5)),
        ]
    );
}

#[test]
fn the_excerpt_is_the_chunk_of_the_best_matching_message() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(
        &conn,
        "s1",
        1709251200000,
        "authentication alpha padded with many extra filler words here to lower its relevance",
    );
    insert_message(&conn, "s1", "user", "authentication beta");
    insert_chunk(
        &conn,
        1,
        "s1",
        "authentication alpha padded with many extra filler words here to lower its relevance — ALPHA_CHUNK_BODY",
    );
    insert_chunk(&conn, 2, "s1", "authentication beta — BETA_CHUNK_BODY");

    let results = search(&conn, "authentication", &SearchOptions::default()).unwrap();

    assert_eq!(
        found(&results),
        [("s1", "authentication beta — BETA_CHUNK_BODY", None)]
    );
}

#[test]
fn the_excerpt_of_two_messages_that_match_equally_is_the_chunk_of_the_earlier_one() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "s1", "claude", "/proj", NOW_MS);
    let first = insert_message(&conn, "s1", "user", "authentication alpha");
    let second = insert_message(&conn, "s1", "user", "authentication gamma");
    insert_chunk_over(
        &conn,
        1,
        "s1",
        "authentication alpha — ALPHA_CHUNK_BODY",
        first,
        first,
    );
    insert_chunk_over(
        &conn,
        2,
        "s1",
        "authentication gamma — GAMMA_CHUNK_BODY",
        second,
        second,
    );

    let results = search(&conn, "authentication", &at_now()).unwrap();

    assert_eq!(
        found(&results),
        [("s1", "authentication alpha — ALPHA_CHUNK_BODY", Some(1))]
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
fn each_session_gets_its_own_best_chunk_when_several_sessions_match() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "s1", "claude", "/proj", NOW_MS);
    insert_session(&conn, "s2", "claude", "/proj", NOW_MS - 365 * MS_PER_DAY);
    let s1_low = insert_message(
        &conn,
        "s1",
        "user",
        "authentication one padded with filler words to lower rank",
    );
    let s2_low = insert_message(
        &conn,
        "s2",
        "user",
        "authentication two padded with filler words to lower rank",
    );
    let s1_best = insert_message(&conn, "s1", "user", "authentication s1 best");
    let s2_best = insert_message(&conn, "s2", "user", "authentication s2 best");
    insert_chunk_over(
        &conn,
        1,
        "s1",
        "authentication one padded with filler words to lower rank — S1_LOW",
        s1_low,
        s1_low,
    );
    insert_chunk_over(
        &conn,
        2,
        "s2",
        "authentication two padded with filler words to lower rank — S2_LOW",
        s2_low,
        s2_low,
    );
    insert_chunk_over(
        &conn,
        3,
        "s1",
        "authentication s1 best — S1_BEST",
        s1_best,
        s1_best,
    );
    insert_chunk_over(
        &conn,
        4,
        "s2",
        "authentication s2 best — S2_BEST",
        s2_best,
        s2_best,
    );

    let results = search(&conn, "authentication", &at_now()).unwrap();

    assert_eq!(
        found(&results),
        [
            ("s1", "authentication s1 best — S1_BEST", Some(3)),
            ("s2", "authentication s2 best — S2_BEST", Some(4)),
        ]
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
