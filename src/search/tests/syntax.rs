use rusqlite::ffi::{self, SQLITE_BUSY, SQLITE_CORRUPT_VTAB, SQLITE_ERROR};
use rusqlite::limits::Limit;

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
            ("red or blue", &["with-or"]),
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
            ("alpha NOT zz", &["alpha-beta"]),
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
        ("NOT beta", "NOT needs a term on its left"),
        ("認証 NOT", "NOT needs a term on its right"),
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
fn quoted_and_boolean_searches_require_a_matching_message_even_with_vectors() {
    let (_dir, conn) = db_with_messages(&[
        ("lexical", "alpha release notes"),
        ("beta", "alpha with beta tag"),
        ("other", "delta tag notes"),
    ]);
    insert_chunk(&conn, 1, "other", "alpha");
    for query in [
        "alpha NOT beta",
        "(alpha NOT beta) OR zeta",
        "alpha AND notes",
        r#""release""#,
        r#""re""#,
    ] {
        let hits = hybrid_search(&conn, query);
        assert_eq!(sorted(ids(&hits.results)), ["lexical"], "{query}");
    }
    mark_automated(&conn, &["lexical", "beta"]);
    assert_eq!(
        search_with_embedder(&conn, Some("alpha NOT beta"), &at_now(), None)
            .unwrap()
            .excluded_automated,
        1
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
        r#""""#,
        r#""xy""#,
    ];
    let vector_queries = ["ui", "zz", "..."];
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
fn short_script_runs_and_frequent_terms_remain_required() {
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
    assert_eq!(found(&japanese), [("s1", "型安全についての議論", None)]);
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
            ("Rust 校正 設定", &["both"]),
            ("うーん", &["sound-mark"]),
        ],
    );
}

#[test]
fn a_short_query_is_not_limited_by_the_number_of_distinct_suffixes() {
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

    let all: Vec<_> = ('a'..='z').map(|last| format!("ab{last}")).collect();
    assert_eq!(ids(&results), all);
}

#[test]
fn short_terms_match_the_source_message_even_at_the_end_and_inside_operators() {
    let (_dir, conn) = db_with_messages(&[
        ("alone", "認証"),
        ("end", "再認証"),
        ("start", "認証する"),
        ("both", "決済と認証"),
        ("other", "決済"),
        ("wild", "a%_"),
    ]);
    conn.seed_message("other", "user", "認証");
    check_queries(
        &conn,
        &at_now(),
        &[
            ("認証", &["alone", "both", "end", "other", "start"]),
            (r#""認証""#, &["alone", "both", "end", "other", "start"]),
            ("決済 AND 認証", &["both"]),
            ("再認証 NOT 認証", &[]),
            ("認証 NOT 決済", &["alone", "end", "other", "start"]),
            ("(決済 OR 再認証) AND 認証", &["both", "end"]),
            ("A%", &["wild"]),
            ("_", &["wild"]),
        ],
    );
}

#[test]
fn literal_terms_search_message_text_without_matching_the_role_column() {
    let (_dir, conn) = db_with_messages(&[("body", "user guide"), ("unrelated", "guide")]);
    check_queries(
        &conn,
        &at_now(),
        &[
            (r#""user""#, &["body"]),
            ("guide NOT user", &["unrelated"]),
            ("gu AND user", &["body"]),
        ],
    );
}

#[test]
fn adding_a_required_short_term_preserves_relevance_among_matching_messages() {
    let (_dir, conn) = db_with_messages(&[
        (
            "a",
            "Rust compiler 設定 with a long unrelated discussion about another project",
        ),
        ("b", "Rust compiler 設定"),
        ("c", "Rust compiler"),
        ("d", "設定"),
    ]);
    conn.seed_message("c", "user", "設定");
    conn.seed_message("a", "user", "Rust compiler");
    for query in [
        "Rust 設定",
        "設定 AND Rust",
        "Rust compiler 設定",
        "設定 AND (Rust OR Swift)",
    ] {
        let out = search(&conn, query, &at_now()).unwrap();
        assert_eq!(ids(&out), ["b", "a"], "{query}");
        assert!(out.iter().all(|row| row.excerpt.contains("設定")));
    }
}

#[test]
fn grouping_required_terms_does_not_change_mixed_search_order() {
    let (_dir, conn) = db_with_messages(&[
        ("a", "設定 Rust compiler"),
        ("b", "設定 Rust Rust compiler"),
    ]);
    let expected = search(&conn, "設定 AND Rust AND compiler", &at_now()).unwrap();
    for query in [
        "(設定 AND Rust) AND compiler",
        "Rust AND (compiler AND 設定)",
    ] {
        assert_eq!(search(&conn, query, &at_now()).unwrap(), expected);
    }
}

#[test]
fn mixed_search_keeps_long_exclusion_lists_out_of_the_fts_parser() {
    let (_dir, conn) = db_with_messages(&[("hit", "設定 Rust"), ("skip", "設定 Rust other")]);
    let query = format!("設定 AND Rust{}", " NOT other".repeat(100));
    assert_eq!(ids(&search(&conn, &query, &at_now()).unwrap()), ["hit"]);
    let alternative = format!("(Rust{}) OR 不在", " NOT other".repeat(100));
    assert_eq!(
        ids(&search(&conn, &alternative, &at_now()).unwrap()),
        ["hit"]
    );
}

#[test]
fn equivalent_mixed_filters_keep_the_positive_terms_relevance() {
    let (_dir, conn) = db_with_messages(&[
        (
            "a",
            "Rust 設定 with a lengthy unrelated account of other tasks",
        ),
        ("z", "Rust Rust 設定"),
        ("excluded", "Rust 設定 java"),
        ("partial", "Rust"),
    ]);
    for query in [
        "Rust AND 設定 NOT java",
        "Rust NOT java AND 設定",
        "(Rust AND 設定) NOT java",
        "(Rust AND 設定 NOT java) OR Swift",
    ] {
        let hits = search(&conn, query, &at_now()).unwrap();
        assert_eq!(ids(&hits), ["z", "a"], "{query}");
    }
}

#[test]
fn an_unsatisfied_alternative_cannot_boost_a_result() {
    let (_dir, conn) = db_with_messages(&[
        ("strong", "Rust Rust config 設定"),
        (
            "weak",
            "Rust config 設定 Python Python Python Python Python",
        ),
        ("third", "Rust config 設定 foo"),
    ]);
    let baseline = search(&conn, "Rust AND 設定", &at_now()).unwrap();
    let mixed = search(&conn, "(Rust AND 設定) OR (Python AND 認証)", &at_now()).unwrap();
    assert_eq!(ids(&mixed), ids(&baseline));
}

#[test]
fn mixed_alternatives_without_a_common_rank_keep_recency_order() {
    let (_dir, conn) = setup_test_db();
    for (id, age, text) in [
        ("new", 0, "alpha 不在"),
        ("middle", 10, "結論"),
        ("old", 20, "alpha alpha 不在"),
    ] {
        insert_user_session(&conn, id, NOW_MS - age * MS_PER_DAY, text);
    }
    for query in ["(alpha AND 不在) OR 結論", "結論 OR (alpha AND 不在)"] {
        let results = search(&conn, query, &at_now()).unwrap();
        assert_eq!(ids(&results), ["new", "middle", "old"], "{query}");
    }
}

#[test]
fn independent_alternatives_keep_the_relevance_of_required_fts_groups() {
    let (_dir, conn) = db_with_messages(&[
        ("a", "結論 Python foo bar baz qux"),
        ("m", "結論 Python Python foo"),
        ("z", "結論 Python Python Python Python Python"),
    ]);
    let expected = search(&conn, "結論 AND Python", &at_now()).unwrap();
    assert_eq!(ids(&expected), ["z", "m", "a"]);
    for query in [
        "((alpha AND 不在) OR 結論) AND ((beta AND absent) OR Python)",
        "((beta AND absent) OR Python) AND ((alpha AND 不在) OR 結論)",
    ] {
        assert_eq!(
            ids(&search(&conn, query, &at_now()).unwrap()),
            ids(&expected),
            "{query}"
        );
    }
}

#[test]
fn reply_batches_reserve_a_parameter_for_the_question() {
    let (_dir, conn) = db_with_messages(&[("s", "Orion")]);
    conn.seed_message("s", "assistant", "approved 42");
    conn.set_limit(Limit::SQLITE_LIMIT_VARIABLE_NUMBER, 16)
        .unwrap();
    let opts = SearchOptions {
        question: Some("Orion".into()),
        ..at_now()
    };
    let query = format!("{}(approved AND 42)", "(missing AND 仮) OR ".repeat(7));
    let mixed = format!("仮 OR {query}");
    check_queries(&conn, &opts, &[(&query, &["s"]), (&mixed, &["s"])]);
}

#[test]
fn partial_candidates_require_all_but_one_distinct_word_and_respect_scope() {
    let (_dir, conn) = db_with_messages(&[
        ("left", "alpha beta"),
        ("middle", "alpha gamma"),
        ("right", "beta gamma"),
        ("weak", "alpha"),
        ("japanese", "alpha 設定"),
        ("bot", "alpha beta gamma"),
    ]);
    mark_automated(&conn, &["bot"]);
    insert_session(&conn, "outside", "claude", "/other", NOW_MS);
    conn.seed_message("outside", "user", "alpha beta gamma");
    let mut opts = at_now();
    check_queries(&conn, &opts, &[("alpha beta delta", &[])]);
    opts.partial = true;
    check_queries(&conn, &opts, &[("alpha beta gamma", &["outside"])]);
    opts.project = Some("/proj".into());
    check_queries(
        &conn,
        &opts,
        &[
            ("alpha beta gamma", &["left", "middle", "right"]),
            ("alpha 設定 delta", &["japanese"]),
            ("alpha beta gamma delta", &[]),
            ("alpha ALPHA delta", &[]),
            ("alpha 設定 例", &[]),
            ("alpha beta gamma AND missing", &[]),
            ("alpha delta", &[]),
            ("\"alpha\" beta gamma", &[]),
            ("alpha AND beta AND gamma", &[]),
        ],
    );
    let results = search(&conn, "alpha beta delta", &opts).unwrap();
    assert_eq!(ids(&results), ["left"]);
    assert!(results[0].excerpt.contains("beta"));
    conn.seed_message("left", "assistant", "alpha beta");
    opts.question = Some("alpha".into());
    check_queries(&conn, &opts, &[("alpha beta delta", &[])]);
}

#[test]
fn partial_matching_uses_the_same_terms_as_full_matching() {
    let (_dir, conn) = db_with_messages(&[
        ("mixed", "alpha 設定 beta"),
        ("prefix", "foo bar"),
        ("particle", "認証設定を確認した"),
    ]);
    let opts = SearchOptions {
        partial: true,
        ..at_now()
    };
    check_queries(
        &conn,
        &opts,
        &[
            ("alpha設定 beta gamma", &["mixed"]),
            ("-foo barx bar", &["prefix"]),
            ("認証設定 を 変更する", &[]),
        ],
    );
}

#[test]
fn turn_search_resets_on_unmatched_questions_and_preserves_reply_scores() {
    let (_dir, conn) = setup_test_db();
    for id in ["active", "reset", "other"] {
        conn.seed_session(id);
    }
    conn.seed_message("active", "user", "Orion 本番");
    conn.seed_message("reset", "user", "Orion 本番");
    conn.seed_message("active", "assistant", "approved");
    conn.seed_message("other", "assistant", "approved");
    conn.seed_message("reset", "user", "unrelated");
    conn.seed_message("reset", "assistant", "approved");
    let best = conn.seed_message("active", "assistant", "approved approved approved");
    for i in 0..10 {
        conn.seed_message("other", "user", &format!("filler {i}"));
    }
    for query in [
        "Orion 本番 approved",
        "approved 本番 Orion",
        "ap 本番 Orion approved",
        "approved 本番 ap Orion",
    ] {
        let Query::Turn(terms) = Query::turn(query).unwrap() else {
            unreachable!()
        };
        let mut hits = TextHits::default();
        hits.collect_turns(&conn, &terms).unwrap();
        assert_eq!(hits.sessions.len(), 1);
        assert_eq!(hits.sessions["active"].row, best);
    }
}

#[test]
fn batched_short_branches_scan_once_without_building_trigram_candidates() {
    let (_dir, conn) = db_with_messages(&[("a", "認 db"), ("b", "認 io"), ("c", "認")]);
    let Query::Text { keyword, .. } = Query::parse(Some("(認 AND db) OR (認 AND io)")).unwrap()
    else {
        panic!("expected a text query");
    };
    assert_eq!(keyword.len(), 2);
    let mut hits = TextHits::default();
    hits.collect_matches(&conn, &keyword, None);
    assert!(hits.first_error.is_none());
    assert_eq!(hits.sessions.len(), 2);
    assert_eq!(hits.sessions["a"].branch, 0);
    assert_eq!(hits.sessions["b"].branch, 1);
    conn.assert_count("temp.sqlite_master WHERE name = 'trigram_uses'", 0);
}
