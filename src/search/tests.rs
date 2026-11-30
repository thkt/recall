mod excerpts;
mod filters;
mod syntax;

use std::fs;
use std::path::Path;

use super::*;
use crate::date::MS_PER_DAY;
use crate::db::{
    open_db, open_db_readonly, replace_with_float32_vectors, seed_session_file, setup_test_db,
};
use crate::embedder::MockEmbedder;
use crate::hybrid::RECENCY_BOOST_WEIGHT;
use crate::indexer::{IndexOptions, index_chunks, index_from_dirs};

const NOW_MS: i64 = 1_750_000_000_000;
const NONE: [&str; 0] = [];

fn insert_session(conn: &Connection, sid: &str, source: &str, project: &str, ts: i64) {
    conn.execute(
            "INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime) VALUES (?1, ?2, '', ?3, ?4, ?5, 0.0)",
            rusqlite::params![sid, source, project, sid, ts],
        ).unwrap();
}

fn insert_user_session(conn: &Connection, sid: &str, ts: i64, text: &str) {
    insert_session(conn, sid, "claude", "/proj", ts);
    insert_message(conn, sid, "user", text);
}

fn insert_undated_session(conn: &Connection, sid: &str) {
    conn.execute(
        "INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime) \
         VALUES (?1, 'claude', '', '/proj', ?1, NULL, 0.0)",
        [sid],
    )
    .unwrap();
}

fn insert_message(conn: &Connection, sid: &str, role: &str, text: &str) -> i64 {
    conn.execute(
        "INSERT INTO messages (session_id, role, text) VALUES (?1, ?2, ?3)",
        rusqlite::params![sid, role, text],
    )
    .unwrap();
    conn.last_insert_rowid()
}

fn insert_null_session_id_message(conn: &Connection, text: &str) {
    conn.execute(
        "INSERT INTO messages (session_id, role, text) VALUES (NULL, 'user', ?1)",
        rusqlite::params![text],
    )
    .unwrap();
}

fn embed_chunk(conn: &Connection, chunk_id: i64, text: &str) {
    let embedding = MockEmbedder::deterministic_vector(text);
    conn.execute(
        "INSERT INTO vec_chunks (chunk_id, embedding) VALUES (?1, vec_int8(?2))",
        rusqlite::params![chunk_id, quantize_int8(&embedding)],
    )
    .unwrap();
}

fn insert_chunk(conn: &Connection, chunk_id: i64, sid: &str, text: &str) {
    conn.execute(
        "INSERT INTO qa_chunks (id, session_id, content, timestamp) VALUES (?1, ?2, ?3, 0)",
        rusqlite::params![chunk_id, sid, text],
    )
    .unwrap();
    embed_chunk(conn, chunk_id, text);
}

fn insert_chunk_over(conn: &Connection, chunk_id: i64, sid: &str, text: &str, lo: i64, hi: i64) {
    conn.execute(
        "INSERT INTO qa_chunks (id, session_id, content, timestamp, src_rowid_lo, src_rowid_hi) \
         VALUES (?1, ?2, ?3, 0, ?4, ?5)",
        rusqlite::params![chunk_id, sid, text, lo, hi],
    )
    .unwrap();
    embed_chunk(conn, chunk_id, text);
}

fn set_session_type(conn: &Connection, sid: &str, session_type: &str) {
    conn.execute(
        "UPDATE sessions SET session_type = ?2 WHERE session_id = ?1",
        rusqlite::params![sid, session_type],
    )
    .unwrap();
}

fn at_now() -> SearchOptions {
    SearchOptions {
        now_ms: Some(NOW_MS),
        ..SearchOptions::default()
    }
}

fn ids(results: &[SearchResult]) -> Vec<&str> {
    results
        .iter()
        .map(|r| r.session.session_id.as_str())
        .collect()
}

fn found(results: &[SearchResult]) -> Vec<(&str, &str, Option<i64>)> {
    results
        .iter()
        .map(|r| {
            (
                r.session.session_id.as_str(),
                r.excerpt.as_str(),
                r.chunk_id,
            )
        })
        .collect()
}

fn found_by_session(results: &[SearchResult]) -> Vec<(&str, &str, Option<i64>)> {
    let mut found = found(results);
    found.sort_unstable();
    found
}

fn hybrid_search(conn: &Connection, query: &str) -> SearchOutcome {
    search_with_embedder(conn, query, &at_now(), Some(&MockEmbedder::new())).unwrap()
}

fn hybrid_search_ids(
    conn: &Connection,
    embedder: &MockEmbedder,
    opts: &SearchOptions,
) -> Vec<String> {
    search_with_embedder(conn, "authentication", opts, Some(embedder))
        .unwrap()
        .results
        .into_iter()
        .map(|r| r.session.session_id)
        .collect()
}

#[test]
fn a_query_matching_no_message_returns_nothing() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", 1709251200000, "hello world");

    let results = search(&conn, "nonexistent_term_xyz", &SearchOptions::default()).unwrap();

    assert_eq!(ids(&results), NONE);
}

#[test]
fn a_limit_of_zero_returns_nothing() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", 1709251200000, "hello world");

    let results = search(
        &conn,
        "hello",
        &SearchOptions {
            limit: 0,
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(ids(&results), NONE);
}

fn seed_new_session_ranked_third_by_text(conn: &Connection) {
    let year_ago = NOW_MS - 365 * MS_PER_DAY;
    insert_user_session(conn, "old-short", year_ago, "authentication notes");
    insert_user_session(conn, "old-medium", year_ago, "authentication notes kept");
    insert_user_session(conn, "new", NOW_MS, "authentication notes kept here");
    insert_session(conn, "old-long", "claude", "/proj", year_ago);
    insert_message(
        conn,
        "old-long",
        "user",
        "authentication notes kept here for later use",
    );
}

#[test]
fn recency_lifts_a_new_session_over_somewhat_better_older_text_matches() {
    let (_dir, conn) = setup_test_db();
    seed_new_session_ranked_third_by_text(&conn);
    let a_century_later_every_session_is_too_old_for_a_boost = SearchOptions {
        now_ms: Some(NOW_MS + 100 * 365 * MS_PER_DAY),
        ..SearchOptions::default()
    };

    let by_text_alone = search(
        &conn,
        "authentication",
        &a_century_later_every_session_is_too_old_for_a_boost,
    )
    .unwrap();
    let results = search(&conn, "authentication", &at_now()).unwrap();

    assert_eq!(
        ids(&by_text_alone),
        ["old-short", "old-medium", "new", "old-long"],
        "shorter messages score higher by text"
    );
    assert_eq!(
        ids(&results),
        ["new", "old-short", "old-medium", "old-long"],
        "old-short scores 16% above new, less than the {RECENCY_BOOST_WEIGHT} that recency adds to a same-day session"
    );
}

#[test]
fn sessions_that_match_equally_at_the_same_time_are_listed_in_session_id_order() {
    let (_dir, conn) = setup_test_db();
    for sid in ["m", "z", "a", "q"] {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS);
        insert_message(&conn, sid, "user", "authentication flow");
    }
    let one = SearchOptions {
        limit: 1,
        ..at_now()
    };

    assert_eq!(
        ids(&search(&conn, "authentication", &at_now()).unwrap()),
        ["a", "m", "q", "z"]
    );
    assert_eq!(ids(&search(&conn, "authentication", &one).unwrap()), ["a"]);
}

#[test]
fn sessions_found_equally_by_the_vector_search_are_listed_in_session_id_order() {
    let (_dir, conn) = setup_test_db();
    for (chunk_id, sid) in [(1, "m"), (2, "z"), (3, "a"), (4, "q")] {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS);
        insert_message(&conn, sid, "user", "unrelated weather topic");
        insert_chunk(&conn, chunk_id, sid, "authentication");
    }

    assert_eq!(
        hybrid_search_ids(&conn, &MockEmbedder::new(), &at_now()),
        ["a", "m", "q", "z"]
    );
}

#[test]
fn the_excerpt_of_two_chunks_at_the_same_vector_distance_is_the_one_with_the_smaller_id() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", NOW_MS, "unrelated weather topic");
    insert_chunk(&conn, 1, "s1", "authentication");
    insert_chunk(&conn, 2, "s1", "authentication");

    let results = hybrid_search(&conn, "authentication").results;

    assert_eq!(found(&results), [("s1", "authentication", Some(1))]);
}

#[test]
fn a_text_match_and_a_vector_match_that_fuse_equally_are_listed_in_session_id_order() {
    let (_dir, conn) = setup_test_db();
    for sid in ["a", "d", "e", "h", "i"] {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS);
        insert_message(&conn, sid, "user", "authentication flow");
    }
    for (chunk_id, sid) in [(1, "b"), (2, "c"), (3, "f"), (4, "g"), (5, "j")] {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS);
        insert_message(&conn, sid, "user", "unrelated weather topic");
        insert_chunk(&conn, chunk_id, sid, "authentication");
    }

    assert_eq!(
        hybrid_search_ids(&conn, &MockEmbedder::new(), &at_now()),
        ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
    );
}

#[test]
fn sessions_that_match_the_text_equally_are_ordered_by_the_vector_search() {
    let (_dir, conn) = setup_test_db();
    for sid in ["a", "b"] {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS);
        insert_message(&conn, sid, "user", "authentication flow");
    }
    insert_chunk(&conn, 1, "a", "authentication flow review");
    insert_chunk(&conn, 2, "b", "authentication");

    assert_eq!(
        hybrid_search_ids(&conn, &MockEmbedder::new(), &at_now()),
        ["b", "a"]
    );
}

#[test]
fn sessions_found_equally_by_the_vector_search_are_ordered_by_the_text_search() {
    let (_dir, conn) = setup_test_db();
    for (sid, message) in [
        ("a", "authentication flow described in a longer message"),
        ("b", "authentication flow"),
    ] {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS);
        insert_message(&conn, sid, "user", message);
    }
    insert_chunk(&conn, 1, "a", "authentication");
    insert_chunk(&conn, 2, "b", "authentication");

    assert_eq!(
        hybrid_search_ids(&conn, &MockEmbedder::new(), &at_now()),
        ["b", "a"]
    );
}

#[test]
fn three_equal_text_matches_share_the_middle_rank_and_follow_the_first_vector_match() {
    let (_dir, conn) = setup_test_db();
    for sid in ["a", "b", "c"] {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS);
        insert_message(&conn, sid, "user", "authentication flow");
    }
    insert_user_session(&conn, "z", NOW_MS, "unrelated weather topic");
    insert_chunk(&conn, 1, "z", "authentication");

    assert_eq!(
        hybrid_search_ids(&conn, &MockEmbedder::new(), &at_now()),
        ["z", "a", "b", "c"]
    );
}

#[test]
fn the_new_session_takes_the_only_slot_even_when_it_ranks_third_by_text() {
    let (_dir, conn) = setup_test_db();
    seed_new_session_ranked_third_by_text(&conn);

    let results = search(
        &conn,
        "authentication",
        &SearchOptions {
            limit: 1,
            ..at_now()
        },
    )
    .unwrap();

    assert_eq!(ids(&results), ["new"]);
}

fn seed_new_session_ranked_fifth_by_text(conn: &Connection) {
    let year_ago = NOW_MS - 365 * MS_PER_DAY;
    for sid in ["old-a", "old-b", "old-c", "old-d"] {
        insert_user_session(conn, sid, year_ago, "authentication notes");
    }
    insert_user_session(conn, "new", NOW_MS, "authentication notes kept");
}

#[test]
fn a_limit_of_one_returns_a_new_session_that_matches_slightly_worse_than_older_ones() {
    let (_dir, conn) = setup_test_db();
    seed_new_session_ranked_fifth_by_text(&conn);

    let results = search(
        &conn,
        "authentication",
        &SearchOptions {
            limit: 1,
            ..at_now()
        },
    )
    .unwrap();

    assert_eq!(ids(&results), ["new"]);
}

#[test]
fn a_limit_of_one_returns_the_newest_of_sessions_whose_text_matches_equally() {
    let (_dir, conn) = setup_test_db();
    for (days_ago, sid) in [(4, "a"), (3, "b"), (2, "c"), (1, "d"), (0, "e")] {
        insert_session(
            &conn,
            sid,
            "claude",
            "/proj",
            NOW_MS - days_ago * MS_PER_DAY,
        );
        insert_message(&conn, sid, "user", "authentication flow");
    }

    let results = search(
        &conn,
        "authentication",
        &SearchOptions {
            limit: 1,
            ..at_now()
        },
    )
    .unwrap();

    assert_eq!(ids(&results), ["e"]);
}

#[test]
fn results_for_a_smaller_limit_are_the_first_results_of_a_larger_limit() {
    let (_dir, conn) = setup_test_db();
    seed_new_session_ranked_fifth_by_text(&conn);
    insert_user_session(
        &conn,
        "mid",
        NOW_MS - 60 * MS_PER_DAY,
        "authentication notes kept here",
    );
    let at_limit = |limit| {
        let results = search(
            &conn,
            "authentication",
            &SearchOptions { limit, ..at_now() },
        )
        .unwrap();
        ids(&results)
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };

    let full = at_limit(10);

    assert_eq!(full.len(), 6);
    for limit in 1..full.len() {
        assert_eq!(at_limit(limit), full[..limit], "limit {limit}");
    }
}

#[test]
fn an_unknown_source_session_ranked_first_does_not_leave_a_limit_of_one_empty() {
    let (_dir, conn) = setup_test_db();
    for sid in ["u1", "u2", "u3"] {
        insert_session(&conn, sid, "mystery_source_v99", "/proj", NOW_MS);
        insert_message(&conn, sid, "user", "authentication");
    }
    insert_user_session(&conn, "valid", NOW_MS, "authentication flow discussion");

    let outcome = search_with_embedder(
        &conn,
        "authentication",
        &SearchOptions {
            limit: 1,
            ..at_now()
        },
        None,
    )
    .unwrap();

    assert_eq!(ids(&outcome.results), ["valid"]);
    assert!(outcome.results_incomplete);
}

#[test]
fn a_session_without_a_timestamp_ranks_below_an_equally_matching_dated_one() {
    let (_dir, conn) = setup_test_db();
    insert_undated_session(&conn, "a-undated");
    insert_message(&conn, "a-undated", "user", "authentication flow");
    insert_session(
        &conn,
        "z-dated",
        "claude",
        "/proj",
        NOW_MS - 365 * MS_PER_DAY,
    );
    insert_message(&conn, "z-dated", "user", "authentication flow");

    let results = search(&conn, "authentication", &at_now()).unwrap();

    assert_eq!(ids(&results), ["z-dated", "a-undated"]);
}

#[test]
fn recency_lifts_a_new_session_over_a_somewhat_better_older_match_in_hybrid_search() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "old", NOW_MS - 365 * MS_PER_DAY, "authentication");
    insert_chunk(&conn, 1, "old", "authentication");
    insert_user_session(
        &conn,
        "new",
        NOW_MS - 90 * MS_PER_DAY,
        "authentication flow discussion",
    );
    insert_chunk(&conn, 2, "new", "authentication flow discussion");

    let results = hybrid_search(&conn, "authentication").results;

    assert_eq!(
        ids(&results),
        ["new", "old"],
        "old ranks first in both legs, 1.7% ahead after fusion; at 90 days new gains 2.5% from recency, and half that would not pass old"
    );
}

fn seed_new_session_ranked_fourth_by_text(conn: &Connection) {
    let year_ago = NOW_MS - 365 * MS_PER_DAY;
    for sid in ["old-a", "old-b", "old-c"] {
        insert_user_session(conn, sid, year_ago, "authentication notes");
    }
    insert_user_session(conn, "new", NOW_MS, "authentication notes kept");
    insert_user_session(conn, "vec-old", year_ago, "unrelated weather topic");
    insert_chunk(conn, 1, "vec-old", "authentication");
}

fn hybrid_search_at_limit(conn: &Connection, limit: usize) -> SearchOutcome {
    search_with_embedder(
        conn,
        "authentication",
        &SearchOptions { limit, ..at_now() },
        Some(&MockEmbedder::new()),
    )
    .unwrap()
}

#[test]
fn hybrid_search_with_a_limit_of_one_returns_a_new_session_ranked_fourth_by_text() {
    let (_dir, conn) = setup_test_db();
    seed_new_session_ranked_fourth_by_text(&conn);

    let outcome = hybrid_search_at_limit(&conn, 1);

    assert_eq!(
        ids(&outcome.results),
        ["new"],
        "the three old text matches share rank 1 and new takes rank 3; fused, new scores 5% below vec-old and 3% below the old text matches, and the {RECENCY_BOOST_WEIGHT} recency boost of a same-day session lifts it to the front"
    );
}

#[test]
fn hybrid_search_with_a_limit_of_one_returns_a_new_session_ranked_fourth_by_vector() {
    let (_dir, conn) = setup_test_db();
    let year_ago = NOW_MS - 365 * MS_PER_DAY;
    for (chunk_id, sid) in [(1, "old-a"), (2, "old-b"), (3, "old-c")] {
        insert_session(&conn, sid, "claude", "/proj", year_ago);
        insert_message(&conn, sid, "user", "unrelated weather topic");
        insert_chunk(&conn, chunk_id, sid, "authentication");
    }
    insert_user_session(&conn, "new", NOW_MS, "unrelated weather topic");
    insert_chunk(&conn, 4, "new", "authentication flow discussion");

    let outcome = hybrid_search_at_limit(&conn, 1);

    assert_eq!(ids(&outcome.results), ["new"]);
}

#[test]
fn hybrid_search_with_a_limit_of_one_returns_the_first_result_of_a_limit_of_ten() {
    let (_dir, conn) = setup_test_db();
    seed_new_session_ranked_fourth_by_text(&conn);
    let at_limit = |limit| {
        ids(&hybrid_search_at_limit(&conn, limit).results)
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };

    let full = at_limit(10);

    assert_eq!(full.len(), 5);
    for limit in 1..full.len() {
        assert_eq!(at_limit(limit), full[..limit], "limit {limit}");
    }
}

fn write_two_claude_logs(claude_dir: &Path) {
    fs::create_dir_all(claude_dir).unwrap();
    fs::write(
            claude_dir.join("sess-alpha.jsonl"),
            concat!(
                r#"{"type":"user","cwd":"/home/me/alpha","slug":"alpha-session","message":{"role":"user","content":"how to implement authentication in Rust"},"timestamp":"2026-03-01T12:00:00Z"}"#,
                "\n",
                r#"{"type":"assistant","message":{"role":"assistant","content":"Use the argon2 crate for password hashing"},"timestamp":"2026-03-01T12:00:01Z"}"#,
            ),
        ).unwrap();
    fs::write(
            claude_dir.join("sess-beta.jsonl"),
            r#"{"type":"user","cwd":"/home/me/beta","slug":"beta-session","message":{"role":"user","content":"explain quicksort algorithm"},"timestamp":"2026-03-02T10:00:00Z"}"#,
        ).unwrap();
}

fn index_claude_logs(conn: &mut Connection, claude_dir: &Path) {
    index_from_dirs(
        conn,
        &IndexOptions::incremental(claude_dir, &claude_dir.join("no-codex-sessions")),
        true,
    )
    .unwrap();
}

#[test]
fn indexed_logs_are_found_by_their_text_and_project() {
    let (_dir, mut conn) = setup_test_db();
    let logs = tempfile::TempDir::new().unwrap();
    write_two_claude_logs(logs.path());
    index_claude_logs(&mut conn, logs.path());
    let alpha = SearchOptions {
        project: Some("/home/me/alpha".to_owned()),
        ..Default::default()
    };

    let authentication = search(&conn, "authentication", &SearchOptions::default()).unwrap();
    let quicksort = search(&conn, "quicksort", &SearchOptions::default()).unwrap();
    let authentication_in_alpha = search(&conn, "authentication", &alpha).unwrap();
    let algorithm_in_alpha = search(&conn, "algorithm", &alpha).unwrap();

    assert_eq!(ids(&authentication), ["sess-alpha"]);
    assert_eq!(ids(&quicksort), ["sess-beta"]);
    assert_eq!(ids(&authentication_in_alpha), ["sess-alpha"]);
    assert_eq!(ids(&algorithm_in_alpha), NONE);
}

#[test]
fn reindexing_unchanged_logs_keeps_one_result_with_its_chunk() {
    let (_dir, mut conn) = setup_test_db();
    let logs = tempfile::TempDir::new().unwrap();
    write_two_claude_logs(logs.path());
    index_claude_logs(&mut conn, logs.path());
    index_chunks(&mut conn).unwrap();
    index_claude_logs(&mut conn, logs.path());

    let results = search(&conn, "authentication", &SearchOptions::default()).unwrap();

    assert_eq!(
        found(&results),
        [(
            "sess-alpha",
            "how to implement authentication in Rust\nUse the argon2 crate for password hashing",
            Some(1)
        )]
    );
}

#[test]
fn a_vector_match_shows_its_closest_chunk() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", NOW_MS, "authentication flow discussion");
    insert_user_session(&conn, "s2", NOW_MS, "unrelated weather topic");
    insert_chunk(&conn, 1, "s2", "totally unrelated weather forecast");
    insert_chunk(&conn, 2, "s2", "authentication");

    let results = hybrid_search(&conn, "authentication").results;

    assert_eq!(
        found_by_session(&results),
        [
            ("s1", "**authentication** flow di...", None),
            ("s2", "authentication", Some(2)),
        ]
    );
}

#[test]
fn a_two_letter_query_is_answered_by_the_vector_leg() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", NOW_MS, "completely separate gardening notes");
    insert_session(&conn, "s2", "claude", "/proj", NOW_MS);
    insert_chunk(&conn, 1, "s2", "ui");

    let results = hybrid_search(&conn, "ui").results;

    assert_eq!(found(&results), [("s2", "ui", Some(1))]);
}

#[test]
fn an_empty_or_blank_query_returns_nothing_even_with_embeddings() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "s1", "claude", "/proj", NOW_MS);
    insert_chunk(&conn, 1, "s1", "some indexed content");
    let embedder = MockEmbedder::new();

    let empty = search_with_embedder(&conn, "", &at_now(), Some(&embedder)).unwrap();
    let blank = search_with_embedder(&conn, "   ", &at_now(), Some(&embedder)).unwrap();

    assert_eq!(ids(&empty.results), NONE);
    assert_eq!(ids(&blank.results), NONE);
}

#[test]
fn a_punctuation_only_query_is_answered_by_the_vector_leg() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "s1", "claude", "/proj", NOW_MS);
    insert_chunk(&conn, 1, "s1", "some indexed content");

    let results = hybrid_search(&conn, "...").results;

    assert_eq!(ids(&results), ["s1"]);
}

#[derive(Clone, Copy, Debug)]
enum SearchState {
    Complete,
    TextFallback,
    Incomplete,
    IncompleteFallback,
}
use SearchState::*;

fn assert_authentication_route(
    conn: &Connection,
    model: Option<&dyn Embed>,
    expected: &[&str],
    state: SearchState,
) {
    let out = search_with_embedder(conn, "authentication", &at_now(), model).unwrap();
    assert_eq!(ids(&out.results), expected);
    assert_eq!(
        (out.vec_degraded, out.results_incomplete),
        match state {
            Complete => (false, false),
            TextFallback => (true, false),
            Incomplete => (false, true),
            IncompleteFallback => (true, true),
        },
        "{state:?}"
    );
}

#[test]
fn a_failing_vector_leg_falls_back_to_text_matches_and_flags_degraded() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", NOW_MS, "authentication flow discussion");
    insert_chunk(&conn, 1, "s1", "content");

    assert_authentication_route(
        &conn,
        Some(&MockEmbedder::failing_after(0)),
        &["s1"],
        TextFallback,
    );
}

#[test]
fn a_failing_vector_leg_ranks_text_matches_as_a_search_without_a_model_does() {
    let repeated = "authentication authentication authentication";
    let mentioned_once = "authentication came up once in a long discussion about deployment \
         pipelines, database migrations, release notes, dashboard layouts, and onboarding \
         checklists for the next quarter";
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "old", "claude", "/proj", NOW_MS - 365 * MS_PER_DAY);
    insert_message(&conn, "old", "user", repeated);
    insert_chunk(&conn, 1, "old", repeated);
    insert_session(&conn, "new", "claude", "/proj", NOW_MS - MS_PER_DAY);
    insert_message(&conn, "new", "user", mentioned_once);
    insert_chunk(&conn, 2, "new", mentioned_once);

    let without_model = search_with_embedder(&conn, "authentication", &at_now(), None).unwrap();
    let failed_vector_leg = search_with_embedder(
        &conn,
        "authentication",
        &at_now(),
        Some(&MockEmbedder::failing_after(0)),
    )
    .unwrap();

    assert_eq!(ids(&without_model.results), ["old", "new"]);
    assert_eq!(ids(&failed_vector_leg.results), ids(&without_model.results));
    assert!(failed_vector_leg.vec_degraded);
}

#[test]
fn a_failing_vector_leg_flags_degraded_even_with_no_text_match() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", NOW_MS, "totally unrelated weather forecast");
    insert_chunk(&conn, 1, "s1", "weather forecast");

    assert_authentication_route(
        &conn,
        Some(&MockEmbedder::failing_after(0)),
        &[],
        TextFallback,
    );
}

#[test]
fn a_failing_vector_leg_flags_degraded_when_every_text_match_is_dropped() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "weird", "gemini", "/proj", NOW_MS);
    insert_message(&conn, "weird", "user", "authentication flow design");
    insert_chunk(&conn, 1, "weird", "authentication flow");

    assert_authentication_route(
        &conn,
        Some(&MockEmbedder::failing_after(0)),
        &[],
        IncompleteFallback,
    );
}

#[test]
fn an_unreadable_vector_table_falls_back_to_text_matches_and_flags_degraded() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", NOW_MS, "authentication flow discussion");
    conn.execute_batch("DROP TABLE vec_chunks;").unwrap();

    assert_authentication_route(&conn, Some(&MockEmbedder::new()), &["s1"], TextFallback);
}

#[test]
fn an_index_without_embeddings_answers_from_text_without_calling_the_model() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", NOW_MS, "authentication flow discussion");
    let model = MockEmbedder::new();
    assert_authentication_route(&conn, Some(&model), &["s1"], Complete);
    assert_eq!(model.calls(), 0);
}

#[test]
fn unreadable_sources_leave_text_and_hybrid_results_incomplete() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "weird", "gemini", "/proj", NOW_MS);
    insert_message(&conn, "weird", "user", "authentication retry logic");
    insert_chunk(&conn, 1, "weird", "authentication retry");

    let model = MockEmbedder::new();
    for readable in [false, true] {
        if readable {
            insert_user_session(&conn, "s1", NOW_MS, "authentication flow design");
            insert_chunk(&conn, 2, "s1", "authentication flow");
        }
        let ids = if readable { &["s1"][..] } else { &[] };
        for embedder in [None, Some(&model as &dyn Embed)] {
            assert_authentication_route(&conn, embedder, ids, Incomplete);
        }
    }
}

#[test]
fn a_skipped_session_tied_at_the_cut_marks_both_rankings_incomplete() {
    let (_dir, conn) = setup_test_db();
    for (chunk, id, source) in [(1, "known", "claude"), (2, "unknown", "other")] {
        insert_session(&conn, id, source, "/proj", NOW_MS);
        insert_message(&conn, id, "user", "authentication");
        insert_chunk(&conn, chunk, id, "authentication");
    }
    let model = MockEmbedder::new();
    let opts = SearchOptions {
        limit: 1,
        ..at_now()
    };
    for embedder in [None, Some(&model as &dyn Embed)] {
        let out = search_with_embedder(&conn, "authentication", &opts, embedder).unwrap();
        assert_eq!(ids(&out.results), ["known"]);
        assert!(out.results_incomplete);
        assert!(!out.vec_degraded);
    }
}

#[test]
fn an_unknown_source_session_too_old_to_reach_the_results_leaves_them_complete() {
    let (_dir, conn) = setup_test_db();
    let year_ago = NOW_MS - 365 * MS_PER_DAY;
    insert_user_session(&conn, "valid", year_ago, "authentication notes");
    insert_session(&conn, "weird", "gemini", "/proj", year_ago);
    insert_message(&conn, "weird", "user", "authentication notes kept");

    let outcome = search_with_embedder(
        &conn,
        "authentication",
        &SearchOptions {
            limit: 1,
            ..at_now()
        },
        None,
    )
    .unwrap();

    assert_eq!(ids(&outcome.results), ["valid"]);
    assert!(!outcome.results_incomplete);
}

#[test]
fn an_unknown_source_session_that_could_not_reach_the_results_leaves_them_complete() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "valid", NOW_MS, "authentication");
    insert_session(&conn, "weird", "gemini", "/proj", NOW_MS);
    insert_message(
        &conn,
        "weird",
        "user",
        "authentication retry logic for the session refresh path in the gateway service",
    );

    let outcome = search_with_embedder(
        &conn,
        "authentication",
        &SearchOptions {
            limit: 1,
            ..at_now()
        },
        None,
    )
    .unwrap();

    assert_eq!(ids(&outcome.results), ["valid"]);
    assert!(!outcome.results_incomplete);
}

#[test]
fn a_session_missing_from_the_sessions_table_marks_the_results_incomplete_when_it_could_rank_first()
{
    let (_dir, conn) = setup_test_db();
    insert_user_session(
        &conn,
        "valid",
        NOW_MS - 365 * MS_PER_DAY,
        "authentication notes",
    );
    insert_message(&conn, "ghost", "user", "authentication notes kept");

    let outcome = search_with_embedder(
        &conn,
        "authentication",
        &SearchOptions {
            limit: 1,
            include_automated: true,
            ..at_now()
        },
        None,
    )
    .unwrap();

    assert_eq!(ids(&outcome.results), ["valid"]);
    assert!(outcome.results_incomplete);
}

#[test]
fn an_unreadable_message_row_flags_incomplete_and_keeps_the_rest() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", NOW_MS, "authentication flow");
    insert_null_session_id_message(&conn, "authentication token");

    let past_the_session_type_filter_that_would_drop_the_null_row = SearchOptions {
        include_automated: true,
        ..at_now()
    };
    let outcome = search_with_embedder(
        &conn,
        "authentication",
        &past_the_session_type_filter_that_would_drop_the_null_row,
        None,
    )
    .unwrap();

    assert_eq!(ids(&outcome.results), ["s1"]);
    assert!(!outcome.vec_degraded);
    assert!(outcome.results_incomplete);
}

#[test]
fn a_session_with_unreadable_metadata_that_matches_best_is_skipped_and_flags_incomplete() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(
        &conn,
        "s1",
        NOW_MS,
        "authentication flow notes for the gateway",
    );
    conn.execute(
        "INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime) \
         VALUES ('garbled', 'claude', '', '/proj', 'garbled', 'yesterday', 0.0)",
        [],
    )
    .unwrap();
    insert_message(&conn, "garbled", "user", "authentication");

    let outcome = search_with_embedder(
        &conn,
        "authentication",
        &SearchOptions {
            limit: 1,
            ..at_now()
        },
        None,
    )
    .unwrap();

    assert_eq!(ids(&outcome.results), ["s1"]);
    assert!(outcome.results_incomplete);
}

#[test]
fn an_unknown_source_vector_match_does_not_take_the_limit_slot() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s_valid", NOW_MS, "authentication flow discussion");
    insert_session(&conn, "s_unknown", "mystery_source_v99", "/proj", NOW_MS);
    insert_message(&conn, "s_unknown", "user", "unrelated topic");
    insert_chunk(&conn, 1, "s_unknown", "authentication");

    let outcome = search_with_embedder(
        &conn,
        "authentication",
        &SearchOptions {
            limit: 1,
            ..at_now()
        },
        Some(&MockEmbedder::new()),
    )
    .unwrap();

    assert_eq!(ids(&outcome.results), ["s_valid"]);
    assert!(outcome.results_incomplete);
}

#[test]
fn a_vector_match_missing_from_the_sessions_table_marks_the_results_incomplete_when_it_could_rank_first()
 {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "valid", NOW_MS, "authentication flow discussion");
    insert_chunk(&conn, 1, "ghost", "authentication");

    let outcome = search_with_embedder(
        &conn,
        "authentication",
        &SearchOptions {
            limit: 1,
            include_automated: true,
            ..at_now()
        },
        Some(&MockEmbedder::new()),
    )
    .unwrap();

    assert_eq!(ids(&outcome.results), ["valid"]);
    assert!(outcome.results_incomplete);
}

#[test]
fn an_unknown_source_vector_match_too_old_to_reach_the_results_leaves_them_complete() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "valid", NOW_MS, "authentication flow discussion");
    insert_session(&conn, "old", "gemini", "/proj", NOW_MS - 365 * MS_PER_DAY);
    insert_message(&conn, "old", "user", "unrelated topic");
    insert_chunk(&conn, 1, "old", "authentication");

    let outcome = hybrid_search_at_limit(&conn, 1);

    assert_eq!(ids(&outcome.results), ["valid"]);
    assert!(!outcome.results_incomplete);
}

#[test]
fn an_unknown_source_session_that_could_not_reach_the_hybrid_results_leaves_them_complete() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "valid", NOW_MS, "authentication");
    insert_chunk(&conn, 1, "valid", "authentication");
    insert_session(&conn, "weird", "gemini", "/proj", NOW_MS);
    insert_message(
        &conn,
        "weird",
        "user",
        "authentication retry logic for the session refresh path in the gateway service",
    );

    let outcome = hybrid_search_at_limit(&conn, 1);

    assert_eq!(ids(&outcome.results), ["valid"]);
    assert!(!outcome.results_incomplete);
}

#[test]
fn a_file_list_cut_by_the_limit_lists_sessions_of_the_same_time_in_session_id_order() {
    let (_dir, conn) = setup_test_db();
    for sid in ["a", "b", "c"] {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS);
        seed_session_file(&conn, sid, "/proj/src/a.rs");
    }
    for sid in ["m", "n"] {
        insert_undated_session(&conn, sid);
        seed_session_file(&conn, sid, "/proj/src/a.rs");
    }
    let opts = SearchOptions {
        file: Some("a.rs".to_owned()),
        limit: 4,
        ..SearchOptions::default()
    };

    let outcome = search_with_embedder(&conn, None, &opts, None).unwrap();

    assert_eq!(ids(&outcome.results), ["a", "b", "c", "m"]);
}

#[test]
fn read_only_hybrid_search_preserves_both_vector_storage_formats() {
    for storage in [VectorStorage::Int8, VectorStorage::Float32] {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("recall.db");
        let conn = open_db(&path).unwrap();
        insert_user_session(&conn, "s1", NOW_MS, "authentication flow discussion");
        insert_user_session(&conn, "s2", NOW_MS, "unrelated topic about weather");
        insert_chunk(&conn, 1, "s2", "authentication");
        if storage == VectorStorage::Float32 {
            replace_with_float32_vectors(&conn);
            conn.execute(
                "INSERT INTO vec_chunks (chunk_id, embedding) VALUES (1, ?1)",
                [f32_as_bytes(&MockEmbedder::deterministic_vector(
                    "authentication",
                ))],
            )
            .unwrap();
        }
        drop(conn);
        let (conn, _) = open_db_readonly(&path).unwrap();
        assert_eq!(vector_storage(&conn).unwrap(), storage);
        let outcome = hybrid_search(&conn, "authentication");
        assert_eq!(
            found_by_session(&outcome.results),
            [
                ("s1", "**authentication** flow di...", None),
                ("s2", "authentication", Some(1)),
            ]
        );
        assert!(!outcome.vec_degraded);
        assert!(!outcome.results_incomplete);
        assert_eq!(vector_storage(&conn).unwrap(), storage);
    }
}
