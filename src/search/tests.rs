use crate::db::VectorStorage;
use crate::test_support::{TestSql as _, capture_warnings, seed_unrecorded_vector};
mod excerpts;
mod filters;
mod ranges;
mod syntax;

use std::fs;

use super::*;
use crate::date::MS_PER_DAY;
use crate::db::{open_db, open_db_readonly, replace_with_float32_vectors, setup_test_db};
use crate::embedder::MockEmbedder;
use crate::indexer::index_chunks;
use crate::test_support::SessionLogs;

const NOW_MS: i64 = 1_750_000_000_000;
const CENTURY_LATER: i64 = NOW_MS + 100 * 365 * MS_PER_DAY;
const NONE: [&str; 0] = [];

fn insert_session(
    conn: &Connection,
    sid: &str,
    source: &str,
    project: &str,
    ts: impl Into<Option<i64>>,
) {
    conn.run("INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime) VALUES (?1, ?2, '', ?3, ?4, ?5, 0.0)", rusqlite::params![sid, source, project, sid, ts.into()]);
}

fn insert_user_session(
    conn: &Connection,
    sid: &str,
    ts: impl Into<Option<i64>>,
    text: &str,
) -> i64 {
    insert_session(conn, sid, "claude", "/proj", ts);
    conn.seed_message(sid, "user", text)
}

fn db_with_messages(messages: &[(&str, &str)]) -> (tempfile::TempDir, Connection) {
    let (dir, conn) = setup_test_db();
    for (sid, text) in messages {
        insert_user_session(&conn, sid, NOW_MS, text);
    }
    (dir, conn)
}

fn insert_chunk(conn: &Connection, chunk_id: i64, sid: &str, text: &str) {
    insert_chunk_over(conn, chunk_id, sid, text, None, None);
}

fn insert_chunk_over(
    conn: &Connection,
    chunk_id: i64,
    sid: &str,
    text: &str,
    lo: impl Into<Option<i64>>,
    hi: impl Into<Option<i64>>,
) {
    conn.run(
        "INSERT INTO qa_chunks (id, session_id, content, timestamp, src_rowid_lo, src_rowid_hi) \
         VALUES (?1, ?2, ?3, 0, ?4, ?5)",
        rusqlite::params![chunk_id, sid, text, lo.into(), hi.into()],
    );
    seed_unrecorded_vector(conn, chunk_id, None, text);
}

fn mark_automated(conn: &Connection, sessions: &[&str]) {
    for &id in sessions {
        conn.run(
            "UPDATE sessions SET session_type = 'automated' WHERE session_id = ?",
            [id],
        );
    }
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

fn sorted<T: Ord>(mut rows: Vec<T>) -> Vec<T> {
    rows.sort_unstable();
    rows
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

fn hybrid_search(conn: &Connection, query: &str) -> SearchOutcome {
    search_with_embedder(conn, query, &at_now(), Some(&MockEmbedder::new())).unwrap()
}

fn ranked_search(
    conn: &Connection,
    model: Option<&dyn Embed>,
    limit: usize,
    now_ms: i64,
) -> SearchOutcome {
    let opts = SearchOptions {
        limit,
        now_ms: Some(now_ms),
        ..Default::default()
    };
    search_with_embedder(conn, "authentication", &opts, model).unwrap()
}

#[test]
fn an_unmatched_query_or_a_zero_limit_returns_no_results() {
    let (_dir, conn) = db_with_messages(&[("s1", "hello world")]);
    for (query, limit) in [("nonexistent_term_xyz", 10), ("hello", 0)] {
        let opts = SearchOptions { limit, ..at_now() };
        assert_eq!(ids(&search(&conn, query, &opts).unwrap()), NONE);
    }
}

#[test]
fn recency_lifts_a_new_session_over_somewhat_better_older_text_matches() {
    let (_dir, conn) = setup_test_db();
    let year_ago = NOW_MS - 365 * MS_PER_DAY;
    for (id, ts, suffix) in [
        ("old-short", year_ago, ""),
        ("old-medium", year_ago, " kept"),
        ("new", NOW_MS, " kept here"),
        ("old-long", year_ago, " kept here for later use"),
    ] {
        insert_user_session(&conn, id, ts, &format!("authentication notes{suffix}"));
    }
    for (clock, order) in [
        (
            CENTURY_LATER,
            ["old-short", "old-medium", "new", "old-long"],
        ),
        (NOW_MS, ["new", "old-short", "old-medium", "old-long"]),
    ] {
        assert_ranked_prefixes(&conn, None, clock, &order);
    }
}

#[test]
fn a_tie_created_by_recency_keeps_the_original_fused_order() {
    let (_dir, conn) = setup_test_db();
    for i in 0..13 {
        let id = match i {
            0 => "z".to_owned(),
            12 => "a".to_owned(),
            _ => i.to_string(),
        };
        let timestamp = if i == 12 { NOW_MS } else { 0 };
        insert_user_session(
            &conn,
            &id,
            timestamp,
            &format!("authentication{}", " filler".repeat(i)),
        );
    }
    insert_chunk(&conn, 1, "6", "authentication");
    assert_ranked_prefixes(
        &conn,
        Some(&MockEmbedder::new()),
        NOW_MS,
        &[
            "6", "z", "a", "1", "2", "3", "4", "5", "7", "8", "9", "10", "11",
        ],
    );
}

#[test]
fn tied_keyword_and_vector_groups_share_mean_ranks_then_use_session_and_chunk_ids() {
    let (_dir, conn) = setup_test_db();
    let last = "j記録\0\"\\";
    let query = "authentication";
    for id in ["i", "a", "d"] {
        insert_user_session(&conn, id, NOW_MS, query);
    }
    insert_user_session(&conn, last, NOW_MS, "unrelated");
    insert_chunk(&conn, 99, last, query);
    assert_eq!(
        ids(&hybrid_search(&conn, query).results),
        [last, "a", "d", "i"]
    );

    for id in ["h", "e"] {
        insert_user_session(&conn, id, NOW_MS, query);
    }
    for (chunk, id) in [(7, "g"), (6, "f"), (2, "b"), (3, "c")] {
        insert_user_session(&conn, id, NOW_MS, "unrelated");
        insert_chunk(&conn, chunk, id, query);
    }
    insert_chunk(&conn, 10, last, query);
    assert_ranked_prefixes(&conn, None, NOW_MS, &["a", "d", "e", "h", "i"]);
    let vector_only = hybrid_search(&conn, "unmatchedneedle");
    assert_eq!(ids(&vector_only.results), ["b", "c", "f", "g", last]);
    let mixed = hybrid_search(&conn, query);
    assert_eq!(
        ids(&mixed.results),
        ["a", "b", "c", "d", "e", "f", "g", "h", "i", last]
    );
    assert_eq!(found(&mixed.results).last(), Some(&(last, query, Some(10))));
}

#[test]
fn a_tie_on_either_search_leg_is_broken_by_the_other_leg() {
    let query = "authentication";
    let lower_rank = "authentication flow described in a longer message";
    for (text_a, chunk_a) in [(query, lower_rank), (lower_rank, query)] {
        let (_dir, conn) = db_with_messages(&[("a", text_a), ("b", query)]);
        insert_chunk(&conn, 1, "a", chunk_a);
        insert_chunk(&conn, 2, "b", query);
        assert_eq!(ids(&hybrid_search(&conn, query).results), ["b", "a"]);
    }
}

fn assert_ranked_prefixes(
    conn: &Connection,
    model: Option<&dyn Embed>,
    now_ms: i64,
    expected: &[&str],
) {
    for limit in (0..=expected.len() + 1).chain([10]) {
        let limited = ranked_search(conn, model, limit, now_ms);
        assert_eq!(
            ids(&limited.results),
            expected[..limit.min(expected.len())],
            "limit {limit}"
        );
    }
}

#[test]
fn text_and_fused_rankings_apply_the_limit_after_recency_and_tie_breaking() {
    let model = MockEmbedder::new();
    let query = "authentication";
    let longer = "authentication flow discussion";
    let unrelated = "unrelated weather topic";
    for (old, age) in [(&["old"][..], 90), (&["old-a", "old-b", "old-c"][..], 0)] {
        let (_dir, conn) = setup_test_db();
        let raw: Vec<_> = old.iter().copied().chain(["new"]).collect();
        let boosted: Vec<_> = ["new"].into_iter().chain(old.iter().copied()).collect();
        for (chunk, &id) in (1..).zip(&raw) {
            let (days, body) = if id == "new" {
                (age, longer)
            } else {
                (365, query)
            };
            insert_user_session(&conn, id, NOW_MS - days * MS_PER_DAY, body);
            insert_chunk(&conn, chunk, id, body);
        }
        let check_order = || {
            assert_ranked_prefixes(&conn, Some(&model), CENTURY_LATER, &raw);
            assert_ranked_prefixes(&conn, Some(&model), NOW_MS, &boosted);
        };
        check_order();
        conn.run("UPDATE messages SET text = ?", [unrelated]);
        check_order();
    }

    let (_dir, conn) = setup_test_db();
    for (day, id) in ["e", "d", "c", "b", "a"].into_iter().enumerate() {
        insert_user_session(&conn, id, NOW_MS - day as i64 * MS_PER_DAY, query);
    }
    assert_ranked_prefixes(&conn, None, NOW_MS, &["e", "d", "c", "b", "a"]);
    insert_user_session(&conn, "a-undated", None, query);
    insert_user_session(&conn, "z-dated", NOW_MS - 365 * MS_PER_DAY, query);
    assert_ranked_prefixes(
        &conn,
        None,
        NOW_MS,
        &["e", "d", "c", "b", "a", "z-dated", "a-undated"],
    );
}

#[test]
fn a_vector_only_hit_and_later_keyword_insertions_keep_their_rank_at_every_limit() {
    let (_dir, conn) = setup_test_db();
    let year_ago = NOW_MS - 365 * MS_PER_DAY;
    for sid in ["old-a", "old-b", "old-c"] {
        insert_user_session(&conn, sid, year_ago, "authentication notes");
    }
    insert_user_session(&conn, "new", NOW_MS, "authentication notes kept");
    insert_user_session(&conn, "vec-old", year_ago, "unrelated weather topic");
    insert_chunk(&conn, 1, "vec-old", "authentication");
    let expected = ["new", "vec-old", "old-a", "old-b", "old-c"];
    assert_ranked_prefixes(&conn, Some(&MockEmbedder::new()), NOW_MS, &expected);

    let expected = ["new", "old-a", "old-b", "old-c", "old-d", "mid"];
    insert_user_session(&conn, "old-d", year_ago, "authentication notes");
    assert_ranked_prefixes(&conn, None, NOW_MS, &expected[..5]);
    insert_user_session(
        &conn,
        "mid",
        NOW_MS - 60 * MS_PER_DAY,
        "authentication notes kept here",
    );
    assert_ranked_prefixes(&conn, None, NOW_MS, &expected);
}

#[test]
fn indexed_logs_keep_their_text_and_project_matches_and_reuse_their_chunks() {
    let (logs, mut conn) = SessionLogs::with_index("claude", "sess-alpha.jsonl");
    fs::write(
            &logs.file,
            concat!(
                r#"{"type":"user","cwd":"/home/me/alpha","slug":"alpha-session","message":{"role":"user","content":"how to implement authentication in Rust"},"timestamp":"2026-03-01T12:00:00Z"}"#,
                "\n",
                r#"{"type":"assistant","message":{"role":"assistant","content":"Use the argon2 crate for password hashing"},"timestamp":"2026-03-01T12:00:01Z"}"#,
            ),
        ).unwrap();
    fs::write(
            logs.claude.join("sess-beta.jsonl"),
            r#"{"type":"user","cwd":"/home/me/beta","slug":"beta-session","message":{"role":"user","content":"explain quicksort algorithm"},"timestamp":"2026-03-02T10:00:00Z"}"#,
        ).unwrap();
    let opts = logs.opts(false);
    opts.scan(&mut conn, true);
    let alpha = SearchOptions {
        project: Some("/home/me/alpha".to_owned()),
        ..Default::default()
    };

    let default = SearchOptions::default();
    for (query, options, expected) in [
        ("authentication", &default, &["sess-alpha"][..]),
        ("quicksort", &default, &["sess-beta"]),
        ("authentication", &alpha, &["sess-alpha"]),
        ("algorithm", &alpha, &NONE),
    ] {
        assert_eq!(ids(&search(&conn, query, options).unwrap()), expected);
    }
    index_chunks(&mut conn).unwrap();
    opts.scan(&mut conn, true);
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

const COMPLETE: (bool, bool) = (false, false);
const TEXT_FALLBACK: (bool, bool) = (true, false);
const INCOMPLETE: (bool, bool) = (false, true);
const INCOMPLETE_FALLBACK: (bool, bool) = (true, true);

#[track_caller]
fn assert_outcome(out: &SearchOutcome, expected: &[&str], flags: (bool, bool)) {
    assert_eq!(ids(&out.results), expected);
    assert_eq!((out.vec_degraded, out.results_incomplete), flags);
}

fn assert_authentication_route(
    conn: &Connection,
    model: Option<&dyn Embed>,
    expected: &[&str],
    flags: (bool, bool),
) {
    let out = search_with_embedder(conn, "authentication", &at_now(), model).unwrap();
    assert_outcome(&out, expected, flags);
}

#[test]
fn absent_empty_and_failed_vector_searches_preserve_the_keyword_order() {
    let (_dir, conn) = setup_test_db();
    let repeated = "authentication authentication authentication";
    let mentioned_once = "authentication came up once in a long discussion about deployment \
        pipelines, database migrations, release notes, dashboard layouts, and onboarding \
        checklists for the next quarter";
    insert_user_session(&conn, "old", NOW_MS - 365 * MS_PER_DAY, repeated);
    insert_user_session(&conn, "new", NOW_MS - MS_PER_DAY, mentioned_once);
    let order = &["old", "new"];
    let model = MockEmbedder::failing_after(0);

    assert_authentication_route(&conn, Some(&model), order, COMPLETE);
    assert_eq!(model.calls(), 0, "there are no stored vectors to query");

    insert_chunk(&conn, 1, "old", repeated);
    insert_chunk(&conn, 2, "new", mentioned_once);
    assert_authentication_route(&conn, None, order, COMPLETE);
    assert_authentication_route(&conn, Some(&model), order, TEXT_FALLBACK);
    assert_eq!(model.calls(), 1);

    conn.batch("DROP TABLE vec_chunks");
    assert_authentication_route(&conn, Some(&model), order, TEXT_FALLBACK);
    assert_eq!(
        model.calls(),
        1,
        "the storage probe failed before embedding"
    );
}

#[test]
fn unreadable_matches_and_vector_failures_set_independent_search_flags() {
    let (_dir, conn) = db_with_messages(&[("weather", "totally unrelated weather forecast")]);
    insert_chunk(&conn, 1, "weather", "weather forecast");
    let failing = MockEmbedder::failing_after(0);
    assert_authentication_route(&conn, Some(&failing), &[], TEXT_FALLBACK);

    insert_session(&conn, "weird", "gemini", "/proj", NOW_MS);
    conn.seed_message("weird", "user", "authentication retry logic");
    insert_chunk(&conn, 2, "weird", "authentication retry");
    conn.batch("DELETE FROM vec_chunks WHERE chunk_id = 1");
    let model = MockEmbedder::new();
    for readable in [false, true] {
        if readable {
            insert_user_session(&conn, "s1", NOW_MS, "authentication flow design");
            insert_chunk(&conn, 3, "s1", "authentication flow");
        }
        let ids = if readable { &["s1"][..] } else { &[] };
        for (embedder, state) in [
            (None, INCOMPLETE),
            (Some(&model as &dyn Embed), INCOMPLETE),
            (Some(&failing as &dyn Embed), INCOMPLETE_FALLBACK),
        ] {
            assert_authentication_route(&conn, embedder, ids, state);
        }
    }
}

fn assert_skipped_at_cutoff(conn: &Connection, model: Option<&dyn Embed>, incomplete: bool) {
    for (limit, warning) in [(1, incomplete), (2, true), (100, true)] {
        let out = ranked_search(conn, model, limit, NOW_MS);
        assert_outcome(&out, &["valid"], (false, warning));
    }
}

#[test]
fn skipped_keyword_hits_fill_no_slots_and_warn_when_their_score_can_reach_the_cutoff() {
    let query = "authentication";
    let weak = "authentication retry logic for the session refresh path in the gateway service";
    let year_ago = NOW_MS - 365 * MS_PER_DAY;
    for (valid, timestamp, unknown, incomplete) in [
        (
            "authentication flow discussion",
            NOW_MS,
            &[query, query, query, weak][..],
            true,
        ),
        (
            "authentication notes",
            year_ago,
            &["authentication notes kept"],
            false,
        ),
        (query, NOW_MS, &[query], true),
        (query, NOW_MS, &[weak], false),
    ] {
        let (_dir, conn) = setup_test_db();
        insert_user_session(&conn, "valid", timestamp, valid);
        for (chunk, &text) in (2..).zip(unknown) {
            let id = chunk.to_string();
            insert_session(&conn, &id, "unknown", "/proj", timestamp);
            conn.seed_message(id.as_str(), "user", text);
            if text == query {
                insert_chunk(&conn, chunk, &id, text);
            }
        }
        insert_chunk(&conn, 1, "valid", query);
        assert_skipped_at_cutoff(&conn, None, incomplete);
        assert_skipped_at_cutoff(&conn, Some(&MockEmbedder::new()), incomplete);
        if valid == query && unknown == [query] {
            for (update, incomplete) in [
                (
                    "UPDATE sessions SET source = CASE session_id WHEN '2' THEN 'claude' ELSE 'unknown' END",
                    true,
                ),
                ("UPDATE sessions SET source = 'claude'", false),
            ] {
                conn.batch(update);
                for model in [None, Some(&MockEmbedder::new() as &dyn Embed)] {
                    let out = ranked_search(&conn, model, 1, NOW_MS);
                    assert_outcome(&out, &["2"], (false, incomplete));
                }
            }
        }
    }
}

#[test]
fn a_missing_session_that_could_rank_first_marks_text_and_vector_results_incomplete() {
    let opts = SearchOptions {
        limit: 1,
        include_automated: true,
        ..at_now()
    };
    let check = |conn: &Connection, model: Option<&dyn Embed>| {
        let out = search_with_embedder(conn, "authentication", &opts, model).unwrap();
        assert_outcome(&out, &["valid"], INCOMPLETE);
    };
    let (_dir, conn) = db_with_messages(&[("valid", "authentication flow discussion")]);
    insert_chunk(&conn, 1, "ghost", "authentication");
    check(&conn, Some(&MockEmbedder::new()));

    let (_dir, conn) = setup_test_db();
    insert_user_session(
        &conn,
        "valid",
        NOW_MS - 365 * MS_PER_DAY,
        "authentication notes",
    );
    conn.seed_message("ghost", "user", "authentication notes kept");
    check(&conn, None);
    ranges::record_message_ranges(&conn);
    check(&conn, None);
}

#[test]
fn null_message_owners_only_raise_a_candidate_error_when_the_filter_keeps_them() {
    let (_dir, conn) = setup_test_db();
    conn.seed_message(None, "user", "authentication token");
    let opts = SearchOptions {
        include_automated: true,
        ..at_now()
    };
    let run = |opts: &SearchOptions| search_with_embedder(&conn, "authentication", opts, None);
    let filtered = run(&at_now()).unwrap();
    assert!(filtered.results.is_empty() && !filtered.results_incomplete);
    let error = run(&opts).unwrap_err();
    assert!(
        matches!(error.downcast_ref::<RecallError>(), Some(RecallError::DataError(message))
             if message.contains("Invalid column type Null")),
        "{error}"
    );

    insert_user_session(&conn, "s1", NOW_MS, "authentication flow");
    let mixed = run(&opts).unwrap();
    assert_outcome(&mixed, &["s1"], INCOMPLETE);
}

#[test]
fn the_first_metadata_warning_follows_keyword_rank_then_id() {
    let (_dir, conn) = db_with_messages(&[("z", "needle"), ("a", "needle"), ("ok", "needle")]);
    conn.batch(
        "UPDATE sessions SET file_path=x'ff' WHERE session_id='a';
                         UPDATE sessions SET timestamp=x'ff' WHERE session_id='z'",
    );
    for (shorter, field) in [(false, "file_path"), (true, "timestamp")] {
        if shorter {
            conn.batch(
                "UPDATE messages SET text='needle with several extra words' WHERE session_id='a'",
            );
        }
        let (out, warnings) =
            capture_warnings(|| search_with_embedder(&conn, "needle", &at_now(), None).unwrap());
        assert_outcome(&out, &["ok"], INCOMPLETE);
        assert!(
            warnings.contains("unreadable_metadata=2")
                && warnings.contains(&format!("name: {field}")),
            "{warnings}"
        );
    }
}

#[test]
fn a_negative_score_with_unreadable_metadata_can_still_reach_the_cutoff() {
    let (_dir, conn) =
        db_with_messages(&[("first", "authentication"), ("valid", "authentication")]);
    conn.batch(
        "INSERT INTO messages(messages, rank) VALUES('rank', 'bm25(0,0,-0.1)');
                UPDATE sessions SET timestamp=NULL;",
    );
    assert_outcome(
        &ranked_search(&conn, None, 1, NOW_MS),
        &["first"],
        (false, false),
    );
    conn.batch("UPDATE sessions SET file_path=x'ff' WHERE session_id='first'");
    assert_skipped_at_cutoff(&conn, None, true);
}

#[test]
fn skipped_hits_use_their_known_timestamp_or_the_upper_bound_for_unreadable_metadata() {
    let (_dir, conn) = db_with_messages(&[("valid", "authentication flow discussion")]);
    insert_session(&conn, "unknown", "unknown", "/proj", NOW_MS);
    conn.seed_message("unknown", "user", "unrelated topic");
    insert_chunk(&conn, 1, "unknown", "authentication");
    for (timestamp, incomplete) in [(NOW_MS, true), (NOW_MS - 365 * MS_PER_DAY, false)] {
        conn.run(
            "UPDATE sessions SET timestamp=? WHERE session_id='unknown'",
            [timestamp],
        );
        assert_skipped_at_cutoff(&conn, Some(&MockEmbedder::new()), incomplete);
    }
    conn.batch(
        "UPDATE sessions SET source='claude', timestamp='yesterday' WHERE session_id='unknown';
        UPDATE messages SET text='authentication' WHERE session_id='unknown';",
    );
    assert_skipped_at_cutoff(&conn, None, true);
    assert_skipped_at_cutoff(&conn, Some(&MockEmbedder::new()), true);
}

#[test]
fn hybrid_search_returns_the_nearest_chunk_on_writable_and_read_only_indexes_of_either_format() {
    for storage in [VectorStorage::Int8, VectorStorage::Float32] {
        let (dir, conn) = db_with_messages(&[
            ("s1", "authentication flow discussion"),
            ("s2", "unrelated weather topic"),
        ]);
        let path = dir.path().join("test.db");
        if storage == VectorStorage::Float32 {
            replace_with_float32_vectors(&conn);
        }
        insert_chunk(&conn, 1, "s2", "totally unrelated weather forecast");
        insert_chunk(&conn, 2, "s2", "authentication");
        let check = |conn: &Connection| {
            assert_eq!(vector_storage(conn).unwrap(), storage);
            let outcome = hybrid_search(conn, "authentication");
            assert_eq!(
                sorted(found(&outcome.results)),
                [
                    ("s1", "**authentication** flow di...", None),
                    ("s2", "authentication", Some(2)),
                ]
            );
            assert!(!outcome.vec_degraded && !outcome.results_incomplete);
        };
        check(&conn);
        drop(conn);
        let original = fs::read(&path).unwrap();
        let (reader, _) = open_db_readonly(&path).unwrap();
        check(&reader);
        assert!(
            fs::read(&path).unwrap() == original,
            "read-only search changed the database"
        );
    }
}
