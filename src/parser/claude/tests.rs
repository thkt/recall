use crate::test_support::turns;

use serde_json::{Value, json};

use super::*;
use crate::parser::Source;
use crate::parser::tests::{parse_at, parse_lines};

#[test]
fn a_session_keeps_nonmeta_turns_and_the_first_visible_header() {
    let parsed = parse_lines(
        Source::Claude,
        &[
            "not valid json",
            r#"{"type":"file-history-snapshot","messageId":"abc","snapshot":{}}"#,
            r#"{"type":"progress","cwd":"","slug":17,"data":{"type":"hook_progress"}}"#,
            r#"{"type":"user","isMeta":true,"cwd":"/ignore","slug":"ignored","timestamp":"2020-01-01T00:00:00Z","message":{"role":"user","content":"private meta"}}"#,
            r#"{"type":"assistant","cwd":"/home/me/project","timestamp":"2026-03-02T00:00:00Z","message":{"role":"assistant","content":[{"type":"text","text":"answer"},{"type":"tool_use","id":"t1","name":"Bash","input":{}},{"type":"thinking","thinking":"hmm"}]}}"#,
            r#"{"type":"user","cwd":"/later","slug":"my-session","timestamp":"2026-03-01T12:00:00Z","message":{"role":"user","content":"hello world"}}"#,
            r#"{"type":"progress","cwd":"/later","slug":"later"}"#,
            "{broken",
        ],
    );
    assert_eq!(
        turns(&parsed),
        [(Role::Assistant, "answer"), (Role::User, "hello world")]
    );
    assert_eq!(parsed.metadata.source, Source::Claude);
    assert_eq!(parsed.diagnostics.invalid_json_lines, 2);
    assert_eq!(parsed.metadata.project, "/home/me/project");
    assert_eq!(parsed.metadata.slug, "my-session");
    assert_eq!(parsed.metadata.timestamp, Some(1_772_366_400_000));
}

#[test]
fn only_turns_check_identity_and_only_nonmeta_turns_contribute_sidechain_evidence() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session.jsonl");
    for (kind, turn) in [
        ("user", true),
        ("assistant", true),
        ("summary", false),
        ("", false),
    ] {
        for id in [None, Some("session"), Some("other")] {
            for flag in [Value::Null, json!(true), json!("true")] {
                for meta in [false, true] {
                    let mut entry = json!({"role":"user","agentId":"agent-a","message":{"content":"Explain {\"isSidechain\":true}"}});
                    if !kind.is_empty() {
                        entry["type"] = json!(kind);
                    }
                    if let Some(id) = id {
                        entry["sessionId"] = json!(id);
                    }
                    if !flag.is_null() {
                        entry["isSidechain"] = flag.clone();
                    }
                    entry["isMeta"] = json!(meta);
                    let bytes = serde_json::to_vec(&entry).unwrap();
                    let origin = parse_at(&path, Source::Claude, bytes).origin;
                    let conflict = turn && id == Some("other");
                    let visible = turn && !meta;
                    assert_eq!(origin.has_records, visible, "{entry}");
                    assert_eq!(origin.identity_conflict, conflict, "{entry}");
                    assert_eq!(
                        origin.automated(),
                        visible && flag == true && !conflict,
                        "{entry}"
                    );
                }
            }
        }
    }
}

#[test]
fn an_agent_log_requires_the_subagents_layout_and_accepts_only_its_own_or_its_parent_id() {
    let root = tempfile::tempdir().unwrap();
    let parent = "11111111-1111-4111-8111-111111111111";
    let turn = json!({"type":"user","sessionId":parent,"agentId":"example","isSidechain":true,"message":{"content":"Review this sample module."}}).to_string();
    let answer = json!({"type":"assistant","sessionId":parent,"agentId":"example","isSidechain":true,"message":{"content":"The sample looks correct."}});
    let both = format!("{turn}\n{answer}\n");
    for (directory, recognized_parent) in [
        ("", None),
        ("subagents", None),
        ("project/subagents", None),
        (&format!("{parent}/other"), None),
        (&format!("{parent}/subagents"), Some(parent)),
        (
            "22222222-2222-4222-8222-222222222222/subagents",
            Some("other"),
        ),
    ] {
        for (file, agent_name) in [
            ("agent-example.jsonl", true),
            ("agent-a.jsonl", true),
            ("agent-other.jsonl", true),
            ("session.jsonl", false),
            ("agent-.jsonl", false),
            ("agent-example.txt", false),
        ] {
            let path = root.path().join(directory).join(file);
            let id = path.file_stem().unwrap().to_str().unwrap();
            let own_id = json!({"type":"user","sessionId":id}).to_string();
            let subagent = agent_name && recognized_parent.is_some();
            let accepts_parent = agent_name && recognized_parent == Some(parent);
            for (body, automated, conflict, turns) in [
                (r#"{"type":"user"}"#, subagent, false, 0),
                (&own_id, subagent, false, 0),
                (&turn, accepts_parent, !accepts_parent, 1),
                (&both, accepts_parent, !accepts_parent, 2),
            ] {
                let parsed = parse_at(&path, Source::Claude, body);
                assert_eq!(parsed.metadata.session_id, id, "{path:?}");
                assert_eq!(parsed.messages.len(), turns, "{path:?}");
                assert_eq!(parsed.origin.automated(), automated, "{path:?}");
                assert_eq!(parsed.origin.identity_conflict, conflict, "{path:?}");
            }
        }
    }
}

#[test]
fn the_record_type_alone_decides_the_role_and_only_boolean_flags_count() {
    let parsed = parse_lines(
        Source::Claude,
        &[
            "null",
            r#"{"type":"progress","cwd":"/project","slug":"from-progress","timestamp":"2026-03-01T00:00:00Z"}"#,
            r#"{"type":"user","role":"assistant","isMeta":"true","isSidechain":"true","message":{"content":"question"}}"#,
            r#"{"type":"human","message":{"content":"a record type no current log uses"}}"#,
            r#"{"role":"assistant","content":[{"type":"text","text":"a record without a type"}]}"#,
            r#"{"type":"user","message":"a message that is a bare string"}"#,
            r#"{"type":"assistant","message":{"content":[{"type":"text","text":"answer"}]}}"#,
            r#"{"type":"user","isMeta":true,"cwd":"/ignored","timestamp":"2020-01-01T00:00:00Z","message":{"content":"meta"}}"#,
        ],
    );
    assert_eq!(
        turns(&parsed),
        [(Role::User, "question"), (Role::Assistant, "answer")]
    );
    assert_eq!(parsed.metadata.project, "/project");
    assert_eq!(parsed.metadata.slug, "from-progress");
    assert_eq!(parsed.metadata.timestamp, Some(1_772_323_200_000));
    assert!(parsed.origin.has_records);
    assert!(!parsed.origin.automated());
    assert!(parsed.diagnostics.is_empty());
}
