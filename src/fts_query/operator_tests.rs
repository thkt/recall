use super::*;
fn operator(query: &str) -> KeywordQuery<'static> {
    prepare_operator_query(query).unwrap().unwrap()
}

#[test]
fn operator_query_is_absent_unless_a_raw_word_is_an_uppercase_operator() {
    for plain in [
        "tokio and async",
        r#""cats AND dogs""#,
        "^OR +NOT -AND",
        r#""OR""#,
    ] {
        assert_eq!(prepare_operator_query(plain), Ok(None), "{plain}");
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
        ("alpha AND zz", r#""alpha""#),
        ("alpha OR zz", r#""alpha""#),
        ("alpha NOT zz", r#""alpha""#),
        (
            "alpha NOT beta NOT zz NOT gamma",
            r#"(("alpha" NOT "beta") NOT "gamma")"#,
        ),
    ] {
        assert_eq!(
            operator(query).match_query.as_deref(),
            Some(expected),
            "{query}"
        );
    }
    assert_eq!(operator("zz AND yy").match_query, None);
}

#[test]
fn operator_scope_controls_embedding_and_session_exclusions() {
    let beta = r#""beta""#;
    let gamma = r#""gamma""#;
    for (query, embedding, excluded) in [
        ("alpha NOT zz", "alpha", &[][..]),
        ("^OR +NOT AND gamma", "OR NOT gamma", &[]),
        (
            "alpha NOT (beta OR gamma)",
            "alpha",
            &[r#"("beta" OR "gamma")"#],
        ),
        ("release AND (alpha NOT beta)", "release alpha", &[beta]),
        ("(alpha NOT beta) NOT gamma", "alpha", &[beta, gamma]),
        ("alpha NOT beta NOT zz NOT gamma", "alpha", &[beta, gamma]),
        ("zz OR (alpha NOT beta)", "zz alpha", &[]),
        ("(alpha NOT beta) OR gamma", "alpha gamma", &[]),
        (
            "alpha NOT (beta NOT gamma)",
            "alpha",
            &[r#"("beta" NOT "gamma")"#],
        ),
    ] {
        let plan = operator(query);
        assert_eq!(plan.embed_text, embedding, "{query}");
        assert_eq!(plan.not_operands, excluded, "{query}");
    }
}

#[test]
fn operator_query_rejects_a_not_without_a_usable_left_side() {
    for (query, message) in [
        (
            "zz NOT beta",
            "NOT needs a left term of at least 3 characters",
        ),
        ("NOT beta", "NOT needs a term on its left"),
        ("alpha AND NOT beta", "NOT needs a term on its left"),
    ] {
        assert_eq!(
            prepare_operator_query(query).unwrap_err().to_string(),
            message,
            "query: {query:?}"
        );
    }
}

#[test]
fn nesting_is_bounded_and_a_chain_of_100_000_nots_renders_without_stack_overflow() {
    let query = format!("alpha{}", " NOT beta".repeat(100_000));

    let unclosed = "(".repeat(MAX_PAREN_DEPTH) + "alpha NOT beta";
    assert_eq!(operator(&unclosed).not_operands, [r#""beta""#]);
    assert!(prepare_operator_query(&format!("({unclosed}")).is_err());
    let rendered = operator(&query);

    assert_eq!(rendered.not_operands.len(), 100_000);
}
