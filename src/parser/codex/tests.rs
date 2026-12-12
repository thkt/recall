use crate::test_support::turns;

use serde_json::json;

use super::*;
use crate::parser::Source;
use crate::parser::tests::{DATED_ROLLOUT, parse_at, parse_lines};

const USER_TURN: &str = r#"{"timestamp":"2026-01-18T01:40:00Z","type":"response_item","payload":{"role":"user","content":[{"type":"input_text","text":"hello"}]}}"#;
#[test]
fn slug_prefers_the_session_directory_then_the_rollout_date_and_keeps_the_filename_short_id() {
    let root = tempfile::tempdir().unwrap();
    for (relative, expected) in [
        (
            format!("sessions/2026/01/18/{DATED_ROLLOUT}").as_str(),
            "2026-01-18-019bccd1",
        ),
        (
            "sessions/2026/01/18/rollout-2026-01-19T00-00-00-x.jsonl",
            "2026-01-18",
        ),
        (DATED_ROLLOUT, "2026-01-18-019bccd1"),
        (
            "rollout-x-019bccd1-564a-73b3-b3b0-f6b12671ed24.jsonl",
            "019bccd1",
        ),
        ("rollout-2026-1-18T01.jsonl", "rollout-"),
        ("rollout-2026-13-01T00-00-00-x.jsonl", "rollout-"),
        ("rollout-2026-02-30T00-00-00-x.jsonl", "rollout-"),
        ("rollout-2026-+3-01T00-00-00-x.jsonl", "rollout-"),
        ("other-2026-01-18.jsonl", "other-20"),
        ("sessions/2026/xx/99/session.jsonl", "session"),
        (
            "sessions/2026/02/30/rollout-2026-01-19T00-00-00-x.jsonl",
            "2026-01-19",
        ),
        (
            "alias-a1b2c3d4-a123-wxyz-zzzz-invalid_tail_here.jsonl",
            "a1b2c3d4",
        ),
    ] {
        let path = root.path().join("archived_sessions").join(relative);
        assert_eq!(
            parse_at(&path, Source::Codex, USER_TURN).metadata.slug,
            expected,
            "{relative}"
        );
    }
}

#[test]
fn only_known_codex_sources_mark_a_session_automated() {
    let parent = "01234567-89AB-CDEF-0123-456789ABCDEF";
    assert!(!codex_automated(&json!({})));
    let check = |source: &Value, legacy: bool| {
        for (thread, automated) in [
            ("subagent", true),
            ("guardian_review", true),
            ("memory_consolidation", true),
            ("user", false),
            ("agent_created_thread", false),
            ("future_feature", false),
        ] {
            let payload = json!({"thread_source":thread,"source":source,"originator":"guardian",
                "agent_nickname":"guardian","parent_thread_id":parent});
            assert_eq!(codex_automated(&payload), automated || legacy, "{payload}");
        }
        assert_eq!(
            codex_automated(&json!({"source":source})),
            legacy,
            "{source}"
        );
    };
    let known = json!([
        {"internal":"guardian"}, {"internal":"memory_consolidation"},
        {"subagent":"review"}, {"subagent":"compact"}, {"subagent":"memory_consolidation"},
        {"subagent":{"other":"guardian"}}
    ]);
    let unknown = json!([
        {"subagent":"review","custom":"human"}, {"subagent":{"other":"guardian","custom":"human"}},
        {"subagent":{"other":"unknown"}}, {"subAgent":"review"}, {"internal":"future"},
        {"subagent":"thread_spawn"}, {"subagent":{"thread_spawn":{}}},
        {"subagent":{"thread_spawn":{"parent_thread_id":parent}}}, {"subagent":{"thread_spawn":{"depth":1}}},
        "subagent", "exec", "vscode", null
    ]);
    for (sources, expected) in [(known, true), (unknown, false)] {
        for source in sources.as_array().unwrap() {
            check(source, expected);
        }
    }
    for (id, depth, expected) in [
        (parent, json!(i32::MIN), true),
        (parent, json!(0), true),
        (parent, json!(i32::MAX), true),
        (parent, json!(i64::from(i32::MIN) - 1), false),
        (parent, json!(i64::from(i32::MAX) + 1), false),
        (parent, json!("1"), false),
        (parent, json!(1.0), false),
        ("bad", json!(1), false),
        ("012345678-9ab-cdef-0123-456789abcdef", json!(1), false),
        ("01234567-89ab-cdef-0123-456789abcdeg", json!(1), false),
    ] {
        check(
            &json!({"subagent":{"thread_spawn":{"parent_thread_id":id,"depth":depth,"agent_nickname":"x"}}}),
            expected,
        );
    }
}

#[test]
fn conflicting_metadata_ids_stay_conflicted_even_after_an_id_matches_again() {
    for (filename, ids, expected, conflict) in [
        (
            "rollout-test",
            &["rollout-next", "fixed", "fixed"][..],
            "fixed",
            true,
        ),
        (
            "rollout-test",
            &["", "rollout-a", "rollout-a"],
            "rollout-a",
            false,
        ),
        (
            "rollout-test",
            &["rollout-a", "rollout-b"],
            "rollout-b",
            true,
        ),
        ("fixed", &["other", "fixed"], "fixed", true),
        ("rollout-test", &["fixed", "fixed"], "fixed", false),
    ] {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join(format!("{filename}.jsonl"));
        let lines = ids
            .iter()
            .map(|id| {
                json!({"type":"session_meta","payload":{"id":id,"thread_source":"guardian_review"}})
                    .to_string()
            })
            .collect::<Vec<_>>();
        let parsed = parse_at(&path, Source::Codex, lines.join("\n"));
        assert_eq!(parsed.metadata.session_id, expected);
        assert_eq!(parsed.origin.identity_conflict, conflict);
        assert_eq!(parsed.origin.automated(), !conflict);
    }
}

#[test]
fn only_response_items_carry_messages_and_only_session_metadata_sets_the_project() {
    let quoted = r#"Explain approval review and {"thread_source":"guardian_review"}"#;
    let user = json!({"type":"response_item","role":"assistant","payload":{
        "role":"user","source":{"subagent":"review"},"content":quoted}});
    let parsed = parse_lines(
        Source::Codex,
        &[
            "null",
            r#"{"type":"session_meta","payload":{"id":17,"thread_source":"subagent"}}"#,
            r#"{"type":"event_msg","role":"user","content":"ignored event"}"#,
            r#"{"type":"turn_context","role":"assistant","content":"ignored context"}"#,
            r#"{"type":"response_item","role":"user","payload":{"role":"developer","content":"ignored developer"}}"#,
            r#"{"type":"response_item","payload":{"role":17,"content":"ignored malformed role"}}"#,
            r#"{"type":"message","role":"user","content":[{"type":"input_text","text":"<environment_context>\nCurrent working directory: /ignored\n</environment_context>"}]}"#,
            r#"{"type":"response_item","payload":{"role":"user","content":[{"type":"input_text","text":"<user_instructions>system instructions</user_instructions>"}]}}"#,
            &user.to_string(),
            r#"{"role":"assistant","content":"a record without a type"}"#,
            r#"{"type":"response_item","payload":{"role":"assistant","content":"answer"}}"#,
        ],
    );

    assert_eq!(
        turns(&parsed),
        [(Role::User, quoted), (Role::Assistant, "answer")]
    );
    assert_eq!(parsed.metadata.project, "");
    assert!(parsed.origin.has_records);
    assert!(!parsed.origin.automated());
    assert!(parsed.diagnostics.is_empty());
}
