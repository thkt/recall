use super::*;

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

#[test]
fn operator_match_expression_obeys_precedence_and_recovers_incomplete_input() {
    for (query, expected) in [
        (
            "alpha OR beta AND gamma",
            r#"("alpha" OR ("beta" AND "gamma"))"#,
        ),
        (
            "(alpha OR beta) AND gamma",
            r#"(("alpha" OR "beta") AND "gamma")"#,
        ),
        (
            "(alpha OR beta AND gamma",
            r#"("alpha" OR ("beta" AND "gamma"))"#,
        ),
        ("() ( ) alpha OR beta", r#"("alpha" OR "beta")"#),
        ("alpha AND \"beta gamma", r#"("alpha" AND "beta gamma")"#),
        ("hello OR", r#""hello""#),
        ("alpha ) NOT beta", r#"("alpha" NOT "beta")"#),
    ] {
        let Query::Text {
            keyword,
            semantic: None,
        } = Query::parse(Some(query)).unwrap()
        else {
            panic!("{query}")
        };
        let [KeywordQuery::Fts(expr)] = keyword.as_slice() else {
            panic!()
        };
        assert_eq!(expr, expected, "{query}");
    }
}

#[test]
fn nesting_is_bounded_and_long_not_chains_do_not_overflow() {
    let unclosed = "(".repeat(32) + "alpha NOT beta";
    assert!(Query::parse(Some(&unclosed)).is_ok());
    assert!(Query::parse(Some(&format!("({unclosed}"))).is_err());
    let query = format!("alpha{}", " NOT beta".repeat(100_000));
    let Query::Text { keyword, .. } = Query::parse(Some(&query)).unwrap() else {
        panic!()
    };
    let [KeywordQuery::Fts(expr)] = keyword.as_slice() else {
        panic!()
    };
    assert_eq!(expr.matches(" NOT ").count(), 100_000);
}

#[test]
fn equivalent_mixed_conjunctions_share_the_same_search_plan() {
    let plan = |query| {
        let Query::Text { keyword, .. } = Query::parse(Some(query)).unwrap() else {
            panic!()
        };
        keyword
    };
    assert_eq!(
        plan("((alpha AND 不在) OR 結論) AND token"),
        plan("(alpha AND 不在 AND token) OR (結論 AND token)")
    );
    assert_eq!(
        plan("(alpha AND 不在) NOT zz"),
        plan("alpha AND 不在 NOT zz")
    );
}
