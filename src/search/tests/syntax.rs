use std::ffi::c_int;

use rusqlite::ffi::{self, SQLITE_BUSY, SQLITE_CORRUPT_VTAB, SQLITE_ERROR};

use super::*;

fn db_with_messages(messages: &[(&str, &str)]) -> (tempfile::TempDir, Connection) {
    let (dir, conn) = setup_test_db();
    for (sid, text) in messages {
        insert_user_session(&conn, sid, NOW_MS, text);
    }
    (dir, conn)
}

macro_rules! query_matches {
    ($name:ident, [$($message:expr),+ $(,)?], $($query:literal => [$($id:literal),*]),+ $(,)?) => {
        #[test]
        fn $name() {
            let (_dir, conn) = db_with_messages(&[$($message),+]);
            $(
                let results = search(&conn, $query, &SearchOptions::default()).unwrap();
                let mut ids: Vec<_> = results.iter().map(|r| r.session.session_id.as_str()).collect();
                ids.sort_unstable();
                let expected: &[&str] = &[$($id),*];
                assert_eq!(ids, expected, "{}", $query);
            )+
        }
    };
}

query_matches!(
    lowercase_and_or_not_in_a_query_are_matched_as_ordinary_words,
    [
        ("with-and", "tokio and async runtime"),
        ("no-and", "tokio async runtime"),
        ("with-not", "please do not panic here"),
        ("no-not", "please do panic here"),
        ("with-or", "pick red or blue paint"),
        ("no-or", "pick red blue paint"),
    ],
    "tokio and async" => ["with-and"],
    "do not panic" => ["with-not"],
    "red or blue" => ["no-or", "with-or"],
);

query_matches!(
    a_short_query_term_matches_the_indexed_words_that_start_with_it,
    [
        ("kube", "kubernetes cluster setup"),
        ("swarm", "docker swarm setup"),
    ],
    "ku" => ["kube"],
    "ku setup" => ["kube"],
);

query_matches!(
    a_short_query_term_matches_an_indexed_word_that_holds_a_quote_character,
    [
        ("quoted", "she said q\"uick replies"),
        ("plain", "nothing to see here"),
    ],
    "q" => ["quoted"],
);

query_matches!(
    a_trailing_uppercase_or_with_nothing_after_it_is_ignored,
    [
        ("hello", "hello world everyone"),
        ("other", "something unrelated entirely"),
    ],
    "hello OR" => ["hello"],
);

query_matches!(
    punctuation_and_quotes_find_literal_message_text,
    [
        ("hyphen", "we added a rate-limit to the gateway"),
        ("apart", "the rate was raised and the limit was lifted; std was imported and collections were listed"),
        ("colon", "import std::collections for the map"),
        ("literal", "set role:user in the config"),
        ("role", "the user asked about roles"),
        ("adjacent", "restart the connection pool before deploy"),
        ("reversed", "the pool needs a connection restart before deploy"),
        ("parens", "call init(pool) twice"),
        ("hamlet", "to be or not to be, that is the question"),
        ("repeated", "to be to be continued"),
        ("whether", "whether or not it works today"),
        ("whether-short", "whether it works today"),
        ("some-value", "set key:\"some value\" in the foo config"),
        ("other-value", "set key:\"other value\" in the foo config"),
        ("tokio", "debugging the tokio scheduler"),
        ("rayon", "debugging the rayon scheduler"),
    ],
    "rate-limit" => ["hyphen"],
    "std::collections" => ["colon"],
    "role:user" => ["literal"],
    "\"connection pool\"" => ["adjacent"],
    "(\"connection pool\")" => ["adjacent"],
    "\"to be or not to be\"" => ["hamlet"],
    "\"whether or not it works\"" => ["whether"],
    "key:\"some value\" (foo)" => ["some-value"],
    "\"tokio" => ["tokio"],
);

query_matches!(
    boolean_queries_select_sessions_by_message_text,
    [
        ("alpha-beta", "alpha release with beta tag"),
        ("alpha-gamma", "alpha release with gamma and zz"),
        ("beta-gamma", "beta tag with gamma"),
        ("gamma-only", "gamma on its own"),
    ],
    "alpha AND beta" => ["alpha-beta"],
    "alpha OR beta" => ["alpha-beta", "alpha-gamma", "beta-gamma"],
    "(alpha OR beta) AND gamma" => ["alpha-gamma", "beta-gamma"],
    "alpha NOT beta" => ["alpha-gamma"],
    "alpha NOT zz" => ["alpha-beta", "alpha-gamma"],
);

query_matches!(
    multilingual_terms_match_indexed_text,
    [
        ("types", "Rust言語の型システム"),
        ("safe", "Rustの型安全について"),
        ("python", "Pythonのパフォーマンス"),
        ("dir", "方針：まとめ 方針*概要 方針（案） ディレクトリ整理の方針"),
        ("korean", "한국어 테스트 메시지입니다"),
        ("slash", "used /challenge to review the plan"),
        ("hiragana", "日本語の文章でひらがなを使う"),
        ("kanji", "日本語だけの文章"),
        ("whole", "the sha256 digest of the file"),
        ("digits", "sha1 hashes computed on 256 cores"),
        ("together", "日本語ドキュメントを校正した"),
        ("apart", "日本語の技術ドキュメントを校正した"),
        ("setting", "GitHub の設定を変えた"),
        ("memo", "GitHub のメモを書いた"),
        ("full", "ＬＯＧＩＮ ボタンを押す"),
        ("sort", "quicksort を実装する"),
        ("compound", "Rustで機械学習を試す"),
        ("split", "Rustで機械の学習を試す"),
        ("lint", "textlintで日本語ドキュメントを校正する"),
        ("workflow", "GitHub ワークフロー を直した"),
        ("adjacent", "漢字、abc"),
        ("intervening-text", "漢字、 and later abc"),
        ("decoy", "のりもの が好き"),
    ],
    "型" => ["safe", "types"],
    "没有" => [],
    "Rust 型安全" => ["safe"],
    "ディレクトリ整理 方針" => ["dir"],
    "테스트" => ["korean"],
    "/challenge" => ["slash"],
    "日本語ひらがな" => ["hiragana"],
    "sha256" => ["whole"],
    "\"日本語ドキュメント\"" => ["lint", "together"],
    "GitHub 設定" => ["setting"],
    "ＬＯＧＩＮ" => ["full"],
    "Rust機械学習" => ["compound"],
    "textlint日本語ドキュメント校正" => ["lint"],
    "textlint 日本語 ドキュメント 校正" => ["lint"],
    "GitHub のワークフロー" => ["workflow"],
    "漢字、abc" => ["adjacent"],
);

#[test]
fn syntax_errors_from_the_parser_and_sqlite_abort_hybrid_search() {
    let (_dir, conn) = db_with_messages(&[("alpha", "alpha release notes")]);
    insert_chunk(&conn, 1, "alpha", "alpha release notes");
    let deep = format!("{}alpha OR beta", "(".repeat(5000));
    let long = format!("alpha{}", " NOT beta".repeat(10_000));
    for (query, expected) in [
        (
            "zz NOT beta",
            "NOT needs a left term of at least 3 characters",
        ),
        ("NOT beta", "NOT needs a term on its left"),
        (deep.as_str(), "parentheses nest deeper than 32 levels"),
        (
            long.as_str(),
            r#"Invalid search query: fts5: parser stack overflow. Use words, "quoted phrases", or AND/OR/NOT operators."#,
        ),
    ] {
        let err = search_with_embedder(
            &conn,
            query,
            &SearchOptions::default(),
            Some(&MockEmbedder::new()),
        )
        .err()
        .expect("query should be rejected");
        assert!(
            matches!(err.downcast_ref::<RecallError>(), Some(RecallError::QuerySyntax(msg)) if msg == expected),
            "{err:?}"
        );
    }
}

#[test]
fn a_match_whose_session_id_is_an_integer_is_an_unreadable_row_instead_of_a_failed_search() {
    let (_dir, conn) = db_with_messages(&[]);
    conn.execute(
        "INSERT INTO messages (session_id, role, text) VALUES (42, 'user', 'alpha notes')",
        [],
    )
    .unwrap();
    let opts = SearchOptions {
        include_automated: true,
        ..Default::default()
    };

    let outcome = search_with_embedder(&conn, "alpha", &opts, None).unwrap();

    assert_eq!(outcome.results.len(), 0);
    assert!(outcome.results_incomplete);
}

fn hybrid_matched_sessions(conn: &Connection, query: &str) -> Vec<String> {
    let embedder = MockEmbedder::new();
    let opts = at_now();
    let mut ids: Vec<String> = search_with_embedder(conn, query, &opts, Some(&embedder))
        .unwrap()
        .results
        .into_iter()
        .map(|r| r.session.session_id)
        .collect();
    ids.sort();
    ids
}

#[test]
fn only_session_wide_exclusions_remove_vector_only_matches() {
    let (_dir, conn) = db_with_messages(&[
        ("lexical", "alpha release notes"),
        ("beta", "beta tag notes"),
        ("other", "delta tag notes"),
        ("nested", "beta gamma notes"),
    ]);
    for (id, sid, text) in [
        (1, "beta", "beta tag notes"),
        (2, "other", "delta tag notes"),
        (3, "nested", "beta gamma notes"),
    ] {
        insert_chunk(&conn, id, sid, text);
    }
    for (query, expected) in [
        ("alpha NOT beta", &["lexical", "other"][..]),
        (
            "(alpha NOT beta) OR zeta",
            &["beta", "lexical", "nested", "other"],
        ),
        (
            "alpha NOT (beta NOT gamma)",
            &["lexical", "nested", "other"],
        ),
    ] {
        assert_eq!(hybrid_matched_sessions(&conn, query), expected, "{query}");
    }
}

#[test]
fn a_failed_not_filter_drops_the_vector_only_sessions_and_marks_the_vector_search_degraded() {
    let (_dir, conn) = db_with_messages(&[
        ("text-hit", "alpha release notes"),
        ("vec-only", "gamma tag notes"),
    ]);
    conn.execute_batch("DROP TABLE messages_data").unwrap();
    let text_hits = HashMap::from([("text-hit".to_owned(), None)]);
    let mut merged = vec![("text-hit".to_owned(), 1.0), ("vec-only".to_owned(), 0.5)];

    let degraded = drop_vec_only_sessions_matching_not(
        &conn,
        &MessageSessions::StoredPerRow,
        &["\"beta\"".to_owned()],
        &text_hits,
        &mut merged,
    );

    assert_eq!(
        (merged, degraded),
        (vec![("text-hit".to_owned(), 1.0)], true)
    );
}

fn hybrid_result_count_and_embed_calls(conn: &Connection, query: &str) -> (usize, usize) {
    let embedder = MockEmbedder::new();
    let opts = at_now();
    let results = search_with_embedder(conn, query, &opts, Some(&embedder))
        .unwrap()
        .results;
    (results.len(), embedder.calls())
}

#[test]
fn empty_queries_skip_embedding_but_a_valid_query_without_trigrams_still_uses_vectors() {
    let (_dir, conn) = db_with_messages(&[("vec-hit", "alpha release notes")]);
    insert_chunk(&conn, 1, "vec-hit", "alpha release notes");

    for query in ["AND", "OR", "( AND )", "", " ", "^", "NEAR(alpha beta)"] {
        assert_eq!(
            hybrid_result_count_and_embed_calls(&conn, query),
            (0, 0),
            "{query:?}"
        );
    }
    for query in ["zz", "\"\"", "\"xy\""] {
        assert_eq!(
            hybrid_result_count_and_embed_calls(&conn, query),
            (1, 1),
            "{query:?}"
        );
    }
}

#[test]
fn the_excluded_automated_count_includes_an_automated_session_matching_an_operator_query() {
    let (_dir, conn) = db_with_messages(&[
        ("auto-alpha", "alpha release notes"),
        ("auto-alpha-beta", "alpha release with beta tag"),
        ("auto-gamma", "gamma release notes"),
        ("human-alpha", "alpha deployment notes"),
    ]);
    for sid in ["auto-alpha", "auto-alpha-beta", "auto-gamma"] {
        conn.execute(
            "UPDATE sessions SET session_type = 'automated' WHERE session_id = ?1",
            [sid],
        )
        .unwrap();
    }

    let count =
        count_excluded_automated(&conn, Some("alpha NOT beta"), &SearchOptions::default()).unwrap();

    assert_eq!(
        count, 1,
        "only auto-alpha matches `alpha NOT beta` among the automated sessions"
    );
}

fn sqlite_failure(code: c_int, message: &str) -> rusqlite::Error {
    rusqlite::Error::SqliteFailure(ffi::Error::new(code), Some(message.to_owned()))
}

#[test]
fn an_fts5_message_is_a_query_syntax_error_only_under_a_plain_sqlite_error_code() {
    assert!(is_fts5_query_syntax_error(&sqlite_failure(
        SQLITE_ERROR,
        "fts5: syntax error near \"\""
    )));
    assert!(is_fts5_query_syntax_error(&sqlite_failure(
        SQLITE_ERROR,
        "fts5: parser stack overflow"
    )));
    assert!(!is_fts5_query_syntax_error(&sqlite_failure(
        SQLITE_CORRUPT_VTAB,
        "fts5: corruption found reading blocks"
    )));
    assert!(!is_fts5_query_syntax_error(&sqlite_failure(
        SQLITE_BUSY,
        "fts5: database is locked"
    )));
}

#[test]
fn a_two_character_japanese_query_finds_the_session() {
    let (_dir, conn) = setup_test_db();
    insert_user_session(&conn, "s1", 1709251200000, "型安全についての議論");

    let results = search(&conn, "型安", &SearchOptions::default()).unwrap();

    assert_eq!(found(&results), [("s1", "**型安全**についての議論", None)]);
}

#[test]
fn short_script_runs_use_the_original_query_and_over_budget_expansions_keep_the_long_term() {
    let (_dir, conn) = db_with_messages(&[
        ("phrase", "これを校正する手順をまとめた"),
        ("both", "Rustで校正と設定の手順"),
        ("rust-only", "Rustのメモをまとめた"),
        ("sound-mark", "それはうーんと悩ましい問題だ"),
        (
            "decoy",
            "うみ うた うし うま うち ーる ーと ーな ーき ーす んご んぶ んか んぼ んじ",
        ),
    ]);
    // Each prefix has at least 15 candidate trigrams. Two prefixes exceed the budget of 100.
    for prefix in ["校正", "する", "設定"] {
        let words: Vec<_> = "案版中後前用例集表記号点字形面"
            .chars()
            .map(|c| format!("{prefix}{c}"))
            .collect();
        insert_user_session(&conn, prefix, NOW_MS, &words.join(" "));
    }
    for (query, expected) in [
        ("校正する", &["phrase"][..]),
        ("Rust 校正 設定", &["both", "rust-only"]),
        ("うーん", &["sound-mark"]),
    ] {
        let results = search(&conn, query, &at_now()).unwrap();
        let mut matched = ids(&results);
        matched.sort_unstable();
        assert_eq!(matched, expected, "{query}");
    }
}

#[test]
fn a_two_letter_query_that_starts_26_equally_frequent_words_searches_the_first_25_in_word_order() {
    let (_dir, conn) = setup_test_db();
    for last in 'a'..='z' {
        let word = format!("ab{last}");
        insert_user_session(&conn, &word, NOW_MS, &word);
    }
    let opts = SearchOptions {
        limit: 30,
        ..at_now()
    };

    let results = search(&conn, "ab", &opts).unwrap();

    assert_eq!(
        ids(&results),
        [
            "aba", "abb", "abc", "abd", "abe", "abf", "abg", "abh", "abi", "abj", "abk", "abl",
            "abm", "abn", "abo", "abp", "abq", "abr", "abs", "abt", "abu", "abv", "abw", "abx",
            "aby",
        ]
    );
}
