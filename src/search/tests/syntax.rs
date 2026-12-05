use rusqlite::ffi::{self, SQLITE_BUSY, SQLITE_CORRUPT_VTAB, SQLITE_ERROR};

use super::*;

#[track_caller]
fn check_queries(conn: &Connection, opts: &SearchOptions, cases: &[(&str, &[&str])]) {
    for &(query, expected) in cases {
        let results = search(conn, query, opts).unwrap();
        assert_eq!(sorted(ids(&results)), expected, "{query}");
    }
}

#[test]
fn keyword_queries_match_literal_boolean_and_multilingual_text() {
    let (_dir, conn) = db_with_messages(&[
        ("with-and", "tokio and async runtime"),
        ("no-and", "tokio async runtime"),
        ("with-not", "please do not panic here"),
        ("no-not", "please do panic here"),
        ("with-or", "pick red or blue paint"),
        ("no-or", "pick red blue paint"),
        ("hello", "hello world everyone"),
        ("other", "something unrelated entirely"),
        ("hyphen", "we added a rate-limit to the gateway"),
        (
            "apart",
            "the rate was raised and the limit was lifted; std was imported and collections were listed",
        ),
        ("colon", "import std::collections for the map"),
        ("literal", "set role:user in the config"),
        ("role", "the user asked about roles"),
        ("adjacent", "restart the connection pool before deploy"),
        (
            "reversed",
            "the pool needs a connection restart before deploy",
        ),
        ("parens", "call init(pool) twice"),
        ("hamlet", "to be or not to be, that is the question"),
        ("repeated", "to be to be continued"),
        ("whether", "whether or not it works today"),
        ("whether-short", "whether it works today"),
        ("some-value", "set key:\"some value\" in the foo config"),
        ("other-value", "set key:\"other value\" in the foo config"),
        ("tokio", "debugging the tokio scheduler"),
        ("rayon", "debugging the rayon scheduler"),
        ("alpha-beta", "alpha release with beta tag"),
        ("alpha-gamma", "alpha release with gamma and zz"),
        ("beta-gamma", "beta tag with gamma"),
        ("gamma-only", "gamma on its own"),
        ("kube", "kubernetes cluster setup"),
        ("swarm", "docker swarm setup"),
        ("quoted", "she said q\"uick replies"),
        ("types", "Rust言語の型システム"),
        ("safe", "Rustの型安全について"),
        ("python", "Pythonのパフォーマンス"),
        (
            "dir",
            "方針：まとめ 方針*概要 方針（案） ディレクトリ整理の方針",
        ),
        ("korean", "한국어 테스트 메시지입니다"),
        ("slash", "used /challenge to review the plan"),
        ("hiragana", "日本語の文章でひらがなを使う"),
        ("kanji", "日本語だけの文章"),
        ("whole", "the sha256 digest of the file"),
        ("digits", "sha1 hashes computed on 256 cores"),
        ("together", "日本語ドキュメントを校正した"),
        ("separate-terms", "日本語の技術ドキュメントを校正した"),
        ("setting", "GitHub の設定を変えた"),
        ("memo", "GitHub のメモを書いた"),
        ("full", "ＬＯＧＩＮ ボタンを押す"),
        ("sort", "quicksort を実装する"),
        ("compound", "Rustで機械学習を試す"),
        ("split", "Rustで機械の学習を試す"),
        ("lint", "textlintで日本語ドキュメントを校正する"),
        ("workflow", "GitHub ワークフロー を直した"),
        ("adjacent-kanji", "漢字、abc"),
        ("intervening-text", "漢字、 and later abc"),
        ("decoy", "のりもの が好き"),
    ]);
    check_queries(
        &conn,
        &SearchOptions::default(),
        &[
            ("tokio and async", &["with-and"]),
            ("do not panic", &["with-not"]),
            ("red or blue", &["no-or", "with-or"]),
            ("hello OR", &["hello"]),
            ("rate-limit", &["hyphen"]),
            ("std::collections", &["colon"]),
            ("role:user", &["literal"]),
            ("\"connection pool\"", &["adjacent"]),
            ("(\"connection pool\")", &["adjacent"]),
            ("\"to be or not to be\"", &["hamlet"]),
            ("\"whether or not it works\"", &["whether"]),
            ("key:\"some value\" (foo)", &["some-value"]),
            ("\"tokio", &["no-and", "tokio", "with-and"]),
            ("alpha AND beta", &["alpha-beta"]),
            (
                "alpha OR beta",
                &["alpha-beta", "alpha-gamma", "beta-gamma"],
            ),
            ("(alpha OR beta) AND gamma", &["alpha-gamma", "beta-gamma"]),
            ("alpha NOT beta", &["alpha-gamma"]),
            ("alpha NOT zz", &["alpha-beta", "alpha-gamma"]),
            ("ku", &["kube"]),
            ("ku setup", &["kube"]),
            ("q", &["hamlet", "quoted", "sort"]),
            ("型", &["safe", "types"]),
            ("没有", &[]),
            ("Rust 型安全", &["safe"]),
            ("ディレクトリ整理 方針", &["dir"]),
            ("테스트", &["korean"]),
            ("/challenge", &["slash"]),
            ("日本語ひらがな", &["hiragana"]),
            ("sha256", &["whole"]),
            ("\"日本語ドキュメント\"", &["lint", "together"]),
            ("GitHub 設定", &["setting"]),
            ("ＬＯＧＩＮ", &["full"]),
            ("Rust機械学習", &["compound"]),
            ("textlint日本語ドキュメント校正", &["lint"]),
            ("textlint 日本語 ドキュメント 校正", &["lint"]),
            ("GitHub のワークフロー", &["workflow"]),
            ("漢字、abc", &["adjacent-kanji"]),
        ],
    );
}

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
        ("alpha AND NOT beta", "NOT needs a term on its left"),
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
        .expect_err("query should be rejected");
        assert!(
            matches!(err.downcast_ref::<RecallError>(), Some(RecallError::QuerySyntax(msg)) if msg == expected),
            "{err:?}"
        );
    }
}

#[test]
fn only_session_wide_exclusions_remove_vector_only_matches() {
    let (_dir, conn) = db_with_messages(&[
        ("lexical", "alpha release notes"),
        ("beta", "alpha release with beta tag"),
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
        let hits = hybrid_search(&conn, query);
        assert_eq!(sorted(ids(&hits.results)), expected, "{query}");
    }
    mark_automated(&conn, &["lexical", "beta", "nested"]);
    insert_user_session(&conn, "human", NOW_MS, "alpha deployment notes");
    assert_eq!(
        count_excluded_automated(&conn, Some("alpha NOT beta"), &at_now()).unwrap(),
        1
    );
}

#[test]
fn a_failed_not_filter_drops_the_vector_only_sessions_and_marks_the_vector_search_degraded() {
    let (_dir, conn) = db_with_messages(&[
        ("text-hit", "alpha release notes"),
        ("vec-only", "gamma tag notes"),
    ]);
    conn.batch("DROP TABLE messages_data");
    let mut ranks = [("text-hit".into(), -1.0)];
    let vectors = [("vec-only".into(), 1, 0.0), ("text-hit".into(), 2, 1.0)];
    let (merged, degraded) = fused_scores(
        &conn,
        &MessageSessions::StoredPerRow,
        &["\"beta\"".to_owned()],
        &mut HashMap::new(),
        &mut ranks,
        &vectors,
    )
    .unwrap();
    assert!(degraded);
    assert_eq!(
        merged,
        HashMap::from([("text-hit", (1.0 / 60.0 + 1.0 / 61.0, Some(2)))])
    );
}

#[test]
fn empty_queries_skip_embedding_but_a_valid_query_without_trigrams_still_uses_vectors() {
    let (_dir, conn) = db_with_messages(&[
        ("other", "completely separate gardening notes"),
        ("vec-hit", "alpha release notes"),
    ]);
    insert_chunk(&conn, 1, "vec-hit", "ui");
    let empty = [
        "AND",
        "OR",
        "( AND )",
        "",
        " ",
        "   ",
        "^",
        "NEAR(alpha beta)",
    ];
    let vector_queries = ["ui", "zz", "...", "\"\"", "\"xy\""];
    for query in empty.into_iter().chain(vector_queries) {
        let embedder = MockEmbedder::new();
        let out = search_with_embedder(&conn, query, &at_now(), Some(&embedder)).unwrap();
        let hit = vector_queries
            .contains(&query)
            .then_some(("vec-hit", "ui", Some(1)));
        assert_eq!(found(&out.results), hit.as_slice(), "{query:?}");
        assert_eq!(embedder.calls(), hit.as_slice().len(), "{query:?}");
    }
}

#[test]
fn an_fts5_message_is_a_query_syntax_error_only_under_a_plain_sqlite_error_code() {
    for code in [SQLITE_ERROR, SQLITE_CORRUPT_VTAB, SQLITE_BUSY] {
        for message in [
            "fts5: syntax error near \"\"",
            "fts5: parser stack overflow",
            "fts5: corruption found reading blocks",
            "fts5: database is locked",
            "database is locked",
        ] {
            let error =
                rusqlite::Error::SqliteFailure(ffi::Error::new(code), Some(message.to_owned()));
            assert_eq!(
                matches!(candidate_query_error(&error), RecallError::QuerySyntax(_)),
                code == SQLITE_ERROR && message != "database is locked",
                "{error}"
            );
        }
    }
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
    insert_user_session(&conn, "s1", 1709251200000, "型安全についての議論");
    let japanese = search(&conn, "型安", &SearchOptions::default()).unwrap();
    assert_eq!(found(&japanese), [("s1", "**型安全**についての議論", None)]);
    for prefix in ["校正", "する", "設定"] {
        let words: Vec<_> = "案版中後前用例集表記号点字形面"
            .chars()
            .map(|c| format!("{prefix}{c}"))
            .collect();
        insert_user_session(&conn, prefix, NOW_MS, &words.join(" "));
    }
    check_queries(
        &conn,
        &at_now(),
        &[
            ("校正する", &["phrase"]),
            ("Rust 校正 設定", &["both", "rust-only"]),
            ("うーん", &["sound-mark"]),
        ],
    );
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

    let first_25: Vec<_> = ('a'..='y').map(|last| format!("ab{last}")).collect();
    assert_eq!(ids(&results), first_25);
}
