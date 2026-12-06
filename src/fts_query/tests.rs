use crate::test_support::TestSql as _;
use std::collections::BTreeSet;

use super::*;
use crate::db::setup_test_db;
use crate::test_support::read_column;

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
    conn.batch(
        "CREATE VIRTUAL TABLE messages USING fts5(session_id UNINDEXED, content);
             INSERT INTO messages VALUES ('login', 'authentication login session');
             INSERT INTO messages VALUES ('authz', 'authorization permission role');
             INSERT INTO messages VALUES ('audit', 'audit logging trace');
             CREATE VIRTUAL TABLE messages_vocab USING fts5vocab(messages, row);",
    );
    conn
}

fn index_with_messages(texts: &[&str]) -> (tempfile::TempDir, Connection) {
    let (dir, conn) = setup_test_db();
    for &text in texts {
        conn.seed_message(text, "user", text);
    }
    (dir, conn)
}

fn plain_match(conn: &Connection, query: &str) -> anyhow::Result<Option<String>> {
    Ok(plain_query(conn, query)?.and_then(|plan| plan.match_query))
}

#[track_caller]
fn assert_match_query(conn: &Connection, query: &str, expected: Option<&str>) {
    assert_eq!(
        plain_match(conn, query).unwrap().as_deref(),
        expected,
        "{query:?}"
    );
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
        assert_match_query(&conn, query, expected);
    }
}

const FTS5_VOCAB_TERM_GE: u32 = 0x0200;
const FTS5_VOCAB_TERM_LE: u32 = 0x0400;

#[test]
fn the_vocabulary_lookup_hands_both_bounds_of_its_range_to_the_vocabulary_table() {
    let (_dir, conn) = setup_test_db();
    let plan = &conn.query_plan(VOCAB_LOOKUP_SQL, ["ab", "ac"])[0];
    let idx_num: u32 = plan
        .split_once("VIRTUAL TABLE INDEX ")
        .and_then(|(_, rest)| rest.split(':').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("no index number in the plan: {plan}"));
    let range_on_term = FTS5_VOCAB_TERM_GE | FTS5_VOCAB_TERM_LE;
    assert_eq!(idx_num & range_on_term, range_on_term, "{plan}");
}

#[test]
fn plain_query_normalization_produces_the_expression_sent_to_sqlite() {
    let conn = setup_fts_db();
    for (query, terms) in [
        ("NEAR(a b) hello", &["hello"][..]),
        (r#"NEAR("x ) y" secret) hello"#, &["hello"]),
        ("NEAR/3(a b c) hello", &["hello"]),
        (r#"NEAR("x ) y" z) hello"#, &["hello"]),
        ("^+hello", &["hello"]),
        ("foo OR bar", &["foo", "bar"]),
        ("foo or bar", &["foo", "bar"]),
        ("foo AND OR bar", &["foo", "bar"]),
        ("AND foo bar", &["foo", "bar"]),
        ("foo OR NEAR(bar baz)", &["foo"]),
        ("foo OR", &["foo"]),
        ("NOT foo NOT", &["foo"]),
        ("neAr/3 alpha beta", &["alpha", "beta"]),
        ("alpha OR NOT beta", &["alpha", "beta"]),
        ("alpha AND ^", &["alpha"]),
        ("alpha AND NEAR(hidden)", &["alpha"]),
        ("NOT secret", &["secret"]),
        ("Not secret", &["secret"]),
        (r#"not"alpha""#, &["not", "alpha"]),
        ("neAr(out (inside) after) end", &["after", "end"]),
        ("字aあア", &["字aあア"]),
        ("abc 字xあア", &["abc"]),
        ("123漢字語", &["123", "漢字語"]),
        ("rate-limit std::io", &["rate-limit", "std::io"]),
        (r#"unbalanced""#, &["unbalanced"]),
        ("alpha AND NEAR(hidden) ^ beta", &["alpha", "AND", "beta"]),
        (r#"alpha AND """#, &["alpha", "AND"]),
        ("foo AND bar", &["foo", "AND", "bar"]),
        (r#""login session" audit"#, &["login session", "audit"]),
        (r#""to be or not to be""#, &["to be or not to be"]),
        (r#"("login session")"#, &["login session"]),
        (r#"key:"some value" (foo)"#, &["key:", "some value", "foo"]),
        (r#""foo bar-baz" qux"#, &["foo bar-baz", "qux"]),
        (r#"alpha "beta gamma"#, &["alpha", "beta gamma"]),
    ] {
        let expression = format!(r#""{}""#, terms.join(r#"" AND ""#));
        assert_match_query(&conn, query, Some(&expression));
    }
}

#[test]
fn empty_or_discarded_terms_skip_search_but_short_terms_retain_embedding_text() {
    let conn = setup_fts_db();
    for query in ["", "  ", "^", "NOT", "AND OR NOT", "NEAR(a b hello"] {
        assert!(plain_query(&conn, query).unwrap().is_none(), "{query:?}");
    }
    for query in ["zz", r#""""#, r#""xy""#] {
        let plan = plain_query(&conn, query).unwrap().unwrap();
        assert_eq!((plan.match_query, plan.embed_text.as_ref()), (None, query));
    }
}

#[test]
fn plain_match_surfaces_vocab_errors() {
    let conn = Connection::open_in_memory().unwrap();
    conn.batch("CREATE TABLE messages_vocab(term TEXT)");
    for term in ["au", "alpha", r#""xy""#] {
        let error = plain_match(&conn, term).unwrap_err();
        assert!(error.is::<VocabLookupError>(), "{term}: {error:#}");
    }
}

#[test]
fn short_terms_count_toward_the_budget_but_only_trigrams_join_the_match_in_query_order() {
    let conn = setup_fts_db();
    conn.batch("INSERT INTO messages(content) VALUES ('設定を 設定の 設定 テスト xy abc abd ab')");
    assert_match_query(
        &conn,
        "GitHub 設定 テス xy ab Actions",
        Some(
            r#""GitHub" AND ("設定の" OR "設定を") AND "テスト" AND ("abc" OR "abd") AND "Actions""#,
        ),
    );
    assert_match_query(&conn, "xy", None);
    let query = plain_match(&conn, "au login").unwrap().unwrap();
    assert_eq!(
        matched_session_ids(&conn, &query),
        BTreeSet::from(["login".to_owned()])
    );
}

#[test]
fn a_hundred_vocab_combinations_expand_and_overflow_leaves_only_fixed_words() {
    let conn = setup_fts_db();
    for i in 0..10 {
        conn.run(
            "INSERT INTO messages(content) VALUES (?1)",
            [format!("aa{i} bb{i}")],
        );
    }
    let query = "Rust aa bb zz Actions";
    let at_cap = plain_match(&conn, query).unwrap().unwrap();
    assert!(at_cap.starts_with(r#""Rust" AND ("aa0" OR "#), "{at_cap}");
    assert!(at_cap.ends_with(r#""bb9") AND "Actions""#), "{at_cap}");
    assert_eq!(at_cap.matches(" OR ").count(), 18);
    conn.batch("INSERT INTO messages(content) VALUES ('aa')");
    assert_match_query(&conn, query, Some(r#""Rust" AND "Actions""#));
    assert_match_query(&conn, "aa bb zz", None);

    conn.batch(
        "CREATE TEMP VIEW messages_vocab AS SELECT term, cnt FROM main.messages_vocab
         UNION ALL SELECT CAST(x'7a7a61ff' AS TEXT), 1;",
    );
    assert!(
        plain_match(&conn, query)
            .unwrap_err()
            .is::<VocabLookupError>()
    );
}

fn matched_session_ids(conn: &Connection, fts_query: &str) -> BTreeSet<String> {
    read_column(
        conn,
        "SELECT DISTINCT session_id FROM messages WHERE messages MATCH ?1",
        [fts_query],
    )
    .unwrap_or_else(|e| panic!("MATCH rejected {fts_query:?}: {e}"))
}

#[test]
fn the_factored_match_string_finds_the_same_sessions_as_the_product_of_its_clauses() {
    let both = ["Rust 設定を テストした", "Rust 設定の テスターを呼んだ"];
    let (_dir, conn) = index_with_messages(&[
        both[0],
        both[1],
        "Rust 設定を変えた",
        "設定を テストをした",
        "Python 設定を テストした",
    ]);
    let factored = plain_match(&conn, "Rust 設定 テス").unwrap().unwrap();
    let product = r#"("Rust" AND "設定を" AND "テスト") OR ("Rust" AND "設定を" AND "テスタ") OR ("Rust" AND "設定の" AND "テスト") OR ("Rust" AND "設定の" AND "テスタ")"#;
    assert!(product.matches(" OR ").count() > factored.matches(" OR ").count());
    let from_product = matched_session_ids(&conn, product);
    let from_factored = matched_session_ids(&conn, &factored);

    assert_eq!(from_factored, from_product);
    assert_eq!(from_factored, BTreeSet::from(both.map(str::to_owned)));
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
