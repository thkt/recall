use std::collections::BTreeSet;

use super::*;
use crate::db::setup_test_db;

#[test]
fn fts_quote_wraps_the_term_and_doubles_literal_quotes() {
    assert_eq!(fts_quote("hello"), r#""hello""#);
    assert_eq!(fts_quote(r#"he"llo"#), r#""he""llo""#);
}

#[test]
fn script_boundaries_resume_after_quotes_and_reset_at_other_characters() {
    for (query, expected) in [
        ("字aあア", "字 a あ ア"),
        ("字、a あ🍵ア", "字、a あ🍵ア"),
        (r#"字"aあ"ア字"#, r#"字"aあ"ア 字"#),
        (r#"字"aあア"#, r#"字"aあア"#),
    ] {
        assert_eq!(segment_script_boundaries(query), expected);
    }
}

fn setup_fts_db() -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE VIRTUAL TABLE messages USING fts5(content);
             INSERT INTO messages(content) VALUES ('authentication login session');
             INSERT INTO messages(content) VALUES ('authorization permission role');
             INSERT INTO messages(content) VALUES ('audit logging trace');
             CREATE VIRTUAL TABLE messages_vocab USING fts5vocab(messages, row);",
    )
    .unwrap();
    conn
}

fn index_with_messages(texts: &[&str]) -> (tempfile::TempDir, Connection) {
    let (dir, conn) = setup_test_db();
    for text in texts {
        conn.execute(
            "INSERT INTO messages (session_id, role, text) VALUES ('s', 'user', ?1)",
            [text],
        )
        .unwrap();
    }
    (dir, conn)
}

#[test]
fn short_words_expand_using_literal_bounded_prefixes_in_the_trigram_vocabulary() {
    let (_dir, conn) = index_with_messages(&[
        "xaby",
        "xabz",
        "xab😀",
        "xacq",
        "xaaq",
        "xab\u{10ffff}",
        "5%x",
        "5_y",
        "5zz",
        "5\\w",
        "設定を変更",
        "設計書",
    ]);
    for (query, expected) in [
        ("ab", Some(r#"("aby" OR "abz" OR "ab😀")"#)),
        ("AB", Some(r#"("aby" OR "abz" OR "ab😀")"#)),
        ("5%", Some(r#""5%x""#)),
        ("5_", Some(r#""5_y""#)),
        ("5\\", Some(r#""5\w""#)),
        ("設定", Some(r#""設定を""#)),
        ("設", Some(r#"("設定を" OR "設計書")"#)),
        ("zz", None),
    ] {
        assert_eq!(
            prepare_match_query(&conn, query).unwrap().as_deref(),
            expected,
            "{query:?}"
        );
    }
}

const FTS5_VOCAB_TERM_GE: u32 = 0x0200;
const FTS5_VOCAB_TERM_LE: u32 = 0x0400;

#[test]
fn the_vocabulary_lookup_hands_both_bounds_of_its_range_to_the_vocabulary_table() {
    let (_dir, conn) = setup_test_db();
    let plan: String = conn
        .query_row(
            &format!("EXPLAIN QUERY PLAN {}", VOCAB_LOOKUP_SQL),
            ["ab", "ac"],
            |row| row.get(3),
        )
        .unwrap();
    let idx_num: u32 = plan
        .split_once("VIRTUAL TABLE INDEX ")
        .and_then(|(_, rest)| rest.split(':').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("no index number in the plan: {plan}"));
    let range_on_term = FTS5_VOCAB_TERM_GE | FTS5_VOCAB_TERM_LE;
    assert_eq!(idx_num & range_on_term, range_on_term, "{plan}");
}

#[test]
fn the_match_string_of_an_expanded_short_word_finds_only_the_message_holding_both_words() {
    let conn = setup_fts_db();
    let query = prepare_match_query(&conn, "au login").unwrap().unwrap();
    let count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM messages WHERE messages MATCH ?1",
            [&query],
            |row| row.get(0),
        )
        .unwrap_or_else(|e| panic!("MATCH rejected {query:?}: {e}"));
    assert_eq!(
        count, 1,
        "expected exactly 'authentication login session' to match, query: {query:?}"
    );
}

#[test]
fn plain_query_normalization_produces_the_expression_sent_to_sqlite() {
    let conn = setup_fts_db();
    for (query, expected) in [
        ("NEAR(a b) hello", r#""hello""#),
        (r#"not"alpha""#, r#""not" AND "alpha""#),
        (r#"NEAR("x ) y" secret) hello"#, r#""hello""#),
        ("neAr/3 alpha beta", r#""alpha" AND "beta""#),
        ("neAr(out (inside) after) end", r#""after" AND "end""#),
        ("NEAR/3(a b c) hello", r#""hello""#),
        (r#"NEAR("x ) y" z) hello"#, r#""hello""#),
        ("foo OR NEAR(bar baz)", r#""foo""#),
        ("^+hello", r#""hello""#),
        ("rate-limit std::io", r#""rate-limit" AND "std::io""#),
        ("unbalanced\"", r#""unbalanced""#),
        ("foo AND bar", r#""foo" AND "AND" AND "bar""#),
        ("foo OR bar", r#""foo" AND "bar""#),
        ("foo or bar", r#""foo" AND "bar""#),
        ("NOT secret", r#""secret""#),
        ("Not secret", r#""secret""#),
        ("foo OR", r#""foo""#),
        ("foo AND OR bar", r#""foo" AND "bar""#),
        ("NOT foo NOT", r#""foo""#),
        ("AND foo bar", r#""foo" AND "bar""#),
        (r#""login session" audit"#, r#""login session" AND "audit""#),
        (r#""to be or not to be""#, r#""to be or not to be""#),
        (r#"("login session")"#, r#""login session""#),
        (
            r#"key:"some value" (foo)"#,
            r#""key:" AND "some value" AND "foo""#,
        ),
        (r#""foo bar-baz" qux"#, r#""foo bar-baz" AND "qux""#),
        (r#"alpha "beta gamma"#, r#""alpha" AND "beta gamma""#),
    ] {
        assert_eq!(
            prepare_match_query(&conn, query).unwrap().as_deref(),
            Some(expected),
            "{query:?}"
        );
    }
}

#[test]
fn empty_input_no_searchable_terms_and_no_trigram_have_distinct_results() {
    let conn = setup_fts_db();
    for (inputs, expected) in [
        (&["", "  "][..], Err(SanitizeError::EmptyInput)),
        (
            &["^", "NOT", "AND OR NOT", "NEAR(a b hello"],
            Err(SanitizeError::NoSearchableTerms),
        ),
        (&["zz", r#""""#, r#""xy""#], Ok(None)),
    ] {
        for query in inputs {
            assert_eq!(prepare_match_query(&conn, query), expected, "{query:?}");
        }
    }
}

#[test]
fn prepare_match_query_surfaces_vocab_errors() {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute("CREATE TABLE messages_vocab(term TEXT)", [])
        .unwrap();
    assert!(matches!(
        prepare_match_query(&conn, "au"),
        Err(SanitizeError::VocabLookupFailed(_))
    ));
}

#[test]
fn short_terms_count_toward_the_budget_but_only_trigrams_join_the_match_in_query_order() {
    let conn = setup_fts_db();
    conn.execute(
        "INSERT INTO messages(content) VALUES ('設定を 設定の 設定 テスト xy abc abd ab')",
        [],
    )
    .unwrap();
    assert_eq!(
        prepare_match_query(&conn, "GitHub 設定 テス xy ab Actions")
            .unwrap()
            .as_deref(),
        Some(
            r#""GitHub" AND ("設定の" OR "設定を") AND "テスト" AND ("abc" OR "abd") AND "Actions""#
        )
    );
    assert_eq!(prepare_match_query(&conn, "xy").unwrap(), None);
}

#[test]
fn a_hundred_vocab_combinations_expand_and_overflow_leaves_only_fixed_words() {
    // With at most 25 terms per lookup, no product from the SQL path equals the prime 101.
    assert_eq!(bounded_combinations(1, 101), None);
    let conn = setup_fts_db();
    for i in 0..10 {
        conn.execute(
            "INSERT INTO messages(content) VALUES (?1)",
            [format!("aa{i} bb{i}")],
        )
        .unwrap();
    }
    let query = "Rust aa bb zz Actions";
    let at_cap = prepare_match_query(&conn, query).unwrap().unwrap();
    assert!(at_cap.starts_with(r#""Rust" AND ("aa0" OR "#), "{at_cap}");
    assert!(at_cap.ends_with(r#""bb9") AND "Actions""#), "{at_cap}");
    assert_eq!(at_cap.matches(" OR ").count(), 18);
    // The extra word counts toward the budget although SQLite cannot match it as a trigram.
    conn.execute("INSERT INTO messages(content) VALUES ('aa')", [])
        .unwrap();
    assert_eq!(
        prepare_match_query(&conn, query).unwrap().as_deref(),
        Some(r#""Rust" AND "Actions""#)
    );
    assert_eq!(prepare_match_query(&conn, "aa bb zz").unwrap(), None);

    conn.execute_batch(
        "CREATE TEMP VIEW messages_vocab AS SELECT term, cnt FROM main.messages_vocab
         UNION ALL SELECT CAST(x'7a7a61ff' AS TEXT), 1;",
    )
    .unwrap();
    assert!(matches!(
        prepare_match_query(&conn, query),
        Err(SanitizeError::VocabLookupFailed(_))
    ));
}

fn matched_session_ids(conn: &Connection, fts_query: &str) -> BTreeSet<String> {
    let mut stmt = conn
        .prepare("SELECT DISTINCT session_id FROM messages WHERE messages MATCH ?1")
        .unwrap();
    stmt.query_map([fts_query], |row| row.get(0))
        .and_then(|rows| rows.collect())
        .unwrap_or_else(|e| panic!("MATCH rejected {fts_query:?}: {e}"))
}

#[test]
fn the_factored_match_string_finds_the_same_sessions_as_the_product_of_its_clauses() {
    let (_dir, conn) = setup_test_db();
    for (session_id, text) in [
        ("both-a", "Rust 設定を テストした"),
        ("both-b", "Rust 設定の テスターを呼んだ"),
        ("no-test", "Rust 設定を変えた"),
        ("no-rust", "設定の テストをした"),
        ("other", "Python 設定を テストした"),
    ] {
        conn.execute(
            "INSERT INTO messages (session_id, role, text) VALUES (?1, 'user', ?2)",
            [session_id, text],
        )
        .unwrap();
    }
    let factored = prepare_match_query(&conn, "Rust 設定 テス")
        .unwrap()
        .unwrap();
    let product = r#"("Rust" AND "設定を" AND "テスト") OR ("Rust" AND "設定を" AND "テスタ") OR ("Rust" AND "設定の" AND "テスト") OR ("Rust" AND "設定の" AND "テスタ")"#;
    assert!(product.matches(" OR ").count() > factored.matches(" OR ").count());
    let from_product = matched_session_ids(&conn, product);
    let from_factored = matched_session_ids(&conn, &factored);

    assert_eq!(from_factored, from_product);
    assert_eq!(
        from_factored.into_iter().collect::<Vec<_>>(),
        ["both-a", "both-b"]
    );
}

#[test]
fn a_trigram_anchor_suppresses_only_unquoted_short_hiragana_lookups() {
    let (_dir, conn) = index_with_messages(&["のりもの", "のーと", "設定を", "テスト", "abc"]);
    for (query, expected) in [
        ("の", r#"("のりも" OR "のーと")"#),
        ("の ワークフロー", r#""ワークフロー""#),
        ("ワークフロー の", r#""ワークフロー""#),
        ("の and", r#""and""#),
        (r#""の" ワークフロー"#, r#""ワークフロー""#),
        (
            "のー 設定 テス ab ワークフロー",
            r#""のーと" AND "設定を" AND "テスト" AND "abc" AND "ワークフロー""#,
        ),
    ] {
        let pieces: Vec<_> = scan_pieces(query, |_| false)
            .map(|(_, piece)| piece)
            .collect();
        assert_eq!(
            expand_short_terms(&conn, &pieces).unwrap().as_deref(),
            Some(expected),
            "{query:?}"
        );
    }
}
