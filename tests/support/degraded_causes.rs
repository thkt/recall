pub(super) fn scan_bare_map_err_into_degraded(content: &str) -> Vec<usize> {
    const NEEDLE: &str = "map_err(|_";
    let code = content
        .lines()
        .map(|line| line.split_once("//").map_or(line, |(code, _)| code))
        .collect::<Vec<_>>()
        .join("\n");

    let mut hits = Vec::new();
    for (start, _) in code.match_indices(NEEDLE) {
        let window: String = code[start..].chars().take(160).collect();
        if window.contains("Degraded") {
            let line_no = code[..start].bytes().filter(|&b| b == b'\n').count() + 1;
            hits.push(line_no);
        }
    }
    hits
}

#[test]
fn scan_flags_single_and_multi_line_closures_but_not_comments_or_other_errors() {
    for (code, expected) in [
        (
            "let e = x.map_err(|_| DegradedReason::ProbeFailed)?;",
            Some(1),
        ),
        (
            "fn f() {\n    x.map_err(|_| {\n        DegradedReason::Disabled\n    })\n}",
            Some(2),
        ),
        ("x.map_err(|_err| DegradedReason::ProbeFailed)?;", Some(1)),
        (
            "/// never `.map_err(|_| DegradedReason::X)`, which erases the cause",
            None,
        ),
        (
            r#"x.map_err(|_| RecallError::DataError("corrupt index".into()))?;"#,
            None,
        ),
    ] {
        assert_eq!(
            scan_bare_map_err_into_degraded(code),
            expected.as_slice(),
            "{code}"
        );
    }
}
