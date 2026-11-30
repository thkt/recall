use super::{CommandOutput, Note, render_json_success};

#[test]
fn a_success_envelope_carries_data_degraded_and_notes() {
    let out = CommandOutput::ok("Sessions: 5".into(), serde_json::json!({"sessions": 5}));

    assert_eq!(
        render_json_success(&out),
        r#"{"data":{"sessions":5},"degraded":false,"notes":[]}"#
    );
}

#[test]
fn a_degraded_success_envelope_carries_its_notes() {
    let out = CommandOutput::with_notes(
        "No matching sessions found.".into(),
        serde_json::json!({"results": []}),
        true,
        vec![Note::new(
            "semantic search unavailable, falling back to FTS",
        )],
    );

    assert_eq!(
        render_json_success(&out),
        r#"{"data":{"results":[]},"degraded":true,"notes":["semantic search unavailable, falling back to FTS"]}"#
    );
}

#[test]
fn a_success_envelope_strips_control_characters_from_every_string_value_and_note() {
    let out = CommandOutput::with_notes(
        String::new(),
        serde_json::json!({
            "session": { "slug": "fix-\u{1b}[1mlogin\u{1b}[0m", "lines": ["a\u{7}", "tab\there\nnext"] },
            "count": 2,
        }),
        true,
        vec![Note::new("see /work/\u{1b}]0;PROJ\u{7}app")],
    );

    assert_eq!(
        render_json_success(&out),
        r#"{"data":{"count":2,"session":{"lines":["a","tab here\nnext"],"slug":"fix-login"}},"degraded":true,"notes":["see /work/app"]}"#
    );
}
