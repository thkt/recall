use std::fs;

use serde_json::json;

use super::*;
use crate::parser::tests::{parse_checked_session, turns, write_test_jsonl as write_jsonl};

#[test]
fn a_session_keeps_nonmeta_turns_and_the_first_visible_header() {
    let tmp = write_jsonl(&[
        r#"{"type":"file-history-snapshot","messageId":"abc","snapshot":{}}"#,
        r#"{"type":"progress","data":{"type":"hook_progress"}}"#,
        r#"{"type":"user","isMeta":true,"cwd":"/ignore","slug":"ignored","timestamp":"2020-01-01T00:00:00Z","message":{"role":"user","content":"private meta"}}"#,
        r#"{"type":"assistant","timestamp":"2026-03-02T00:00:00Z","message":{"role":"assistant","content":[{"type":"text","text":"answer"},{"type":"tool_use","id":"t1","name":"Bash","input":{}},{"type":"thinking","thinking":"hmm"}]}}"#,
        r#"{"type":"user","cwd":"/home/me/project","slug":"my-session","timestamp":"2026-03-01T12:00:00Z","message":{"role":"user","content":"hello world"}}"#,
        r#"{"type":"progress","cwd":"/later","slug":"later"}"#,
    ]);
    let parsed = parse_checked_session(tmp.path(), Source::Claude);
    assert_eq!(
        turns(&parsed),
        [(Role::Assistant, "answer"), (Role::User, "hello world")]
    );
    assert_eq!(parsed.metadata.source, Source::Claude);
    assert_eq!(parsed.metadata.project, "/home/me/project");
    assert_eq!(parsed.metadata.slug, "my-session");
    assert_eq!(parsed.metadata.timestamp, Some(1_772_366_400_000));
}

#[test]
fn invalid_json_lines_are_skipped_and_counted() {
    let tmp = write_jsonl(&[
        "not valid json",
        r#"{"type":"user","message":{"role":"user","content":"ok"},"timestamp":"2026-03-01T00:00:00Z"}"#,
        "{broken",
    ]);

    let parsed = parse_checked_session(tmp.path(), Source::Claude);

    assert_eq!(turns(&parsed), [(Role::User, "ok")]);
    assert_eq!(parsed.diagnostics.invalid_json_lines, 2);
}

#[test]
fn without_a_slug_the_start_of_the_session_id_becomes_the_slug() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("fallback-session-0001.jsonl");
    fs::write(
        &path,
        r#"{"type":"user","message":{"role":"user","content":"hi"},"timestamp":"2026-03-01T00:00:00Z"}"#,
    )
    .unwrap();

    assert_eq!(
        parse_checked_session(&path, Source::Claude).metadata.slug,
        "fallback-ses"
    );
}

#[test]
fn a_session_without_turns_is_kept_with_no_messages() {
    let tmp = write_jsonl(&[
        r#"{"type":"progress","data":{"type":"hook_progress"}}"#,
        r#"{"type":"file-history-snapshot","messageId":"abc","snapshot":{}}"#,
    ]);

    assert_eq!(
        turns(&parse_checked_session(tmp.path(), Source::Claude)),
        []
    );
}

#[test]
fn files_touched_by_tools_are_listed_once_in_first_seen_order() {
    let tmp = write_jsonl(&[
        r#"{"type":"user","message":{"role":"user","content":"edit the file twice"},"timestamp":"2026-03-01T00:00:00Z"}"#,
        r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Edit","input":{"file_path":"/proj/same.rs","old_string":"a","new_string":"b"}},{"type":"tool_use","id":"t2","name":"Write","input":{"file_path":"/proj/other.rs","content":"c"}}]},"timestamp":"2026-03-01T00:00:01Z"}"#,
        r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"t3","name":"Edit","input":{"file_path":"/proj/same.rs","old_string":"b","new_string":"d"}}]},"timestamp":"2026-03-01T00:00:02Z"}"#,
    ]);

    assert_eq!(
        parse_checked_session(tmp.path(), Source::Claude).scanned_files,
        ["/proj/same.rs", "/proj/other.rs"]
    );
}

#[test]
fn only_turns_check_identity_and_only_nonmeta_turns_contribute_sidechain_evidence() {
    let path = Path::new("session.jsonl");
    for (entry, expected) in [
        (
            json!({"type":"user","isSidechain":true,"message":{"content":"help"}}),
            (true, true, false),
        ),
        (
            json!({"type":"assistant","isSidechain":true,"message":{"content":[]}}),
            (true, true, false),
        ),
        (
            json!({"type":"user","isSidechain":"true","message":{"content":"help"}}),
            (true, false, false),
        ),
        (
            json!({"type":"summary","isSidechain":true}),
            (false, false, false),
        ),
        (
            json!({"type":"user","agentId":"agent-a","message":{"content":"Explain {\"isSidechain\":true}"}}),
            (true, false, false),
        ),
        (
            json!({"role":"user","sessionId":"unrelated","isSidechain":true,"content":"human question"}),
            (false, false, false),
        ),
        (
            json!({"type":"user","isMeta":true,"sessionId":"session","isSidechain":true}),
            (false, false, false),
        ),
        (
            json!({"type":"user","isMeta":true,"sessionId":"other","isSidechain":true}),
            (false, false, true),
        ),
    ] {
        let mut log = ClaudeOrigin::new(path, "session");
        log.observe(&entry);
        let origin = log.origin;
        assert_eq!(
            (
                origin.has_records,
                origin.automated(),
                origin.identity_conflict
            ),
            expected,
            "{entry}"
        );
    }
}

#[test]
fn an_agent_log_requires_the_subagents_layout_and_accepts_only_its_own_or_its_parent_id() {
    let root = tempfile::tempdir().unwrap();
    let parent = "11111111-1111-4111-8111-111111111111";
    let turn = json!({"type":"user","sessionId":parent,"agentId":"example","isSidechain":true,"message":{"content":"Review this sample module."}}).to_string();
    let answer = json!({"type":"assistant","sessionId":parent,"agentId":"example","isSidechain":true,"message":{"content":"The sample looks correct."}});
    let both = format!("{turn}\n{answer}\n");
    for (relative, subagent, parent_matches) in [
        (
            &format!("{parent}/subagents/agent-example.jsonl")[..],
            true,
            true,
        ),
        (
            "22222222-2222-4222-8222-222222222222/subagents/agent-example.jsonl",
            true,
            false,
        ),
        ("subagents/agent-a.jsonl", false, false),
        ("project/subagents/agent-a.jsonl", false, false),
        (&format!("{parent}/subagents/session.jsonl"), false, false),
        (&format!("{parent}/subagents/agent-.jsonl"), false, false),
        (
            &format!("{parent}/subagents/agent-example.txt"),
            false,
            false,
        ),
        ("agent-example.jsonl", false, false),
        ("agent-other.jsonl", false, false),
        ("agent-.jsonl", false, false),
        ("session.jsonl", false, false),
        ("agent-example.txt", false, false),
    ] {
        let path = root.path().join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let id = path.file_stem().unwrap().to_str().unwrap();
        let own_id = json!({"type":"user","sessionId":id}).to_string();
        for (body, automated, conflict, turns) in [
            (r#"{"type":"user"}"#, subagent, false, 0),
            (&own_id, subagent, false, 0),
            (&turn, parent_matches, !parent_matches, 1),
            (&both, parent_matches, !parent_matches, 2),
        ] {
            fs::write(&path, body).unwrap();
            let parsed = parse_checked_session(&path, Source::Claude);
            assert_eq!(parsed.metadata.session_id, id, "{relative}");
            assert_eq!(parsed.messages.len(), turns, "{relative}");
            assert_eq!(parsed.origin.automated(), automated, "{relative}");
            assert_eq!(parsed.origin.identity_conflict, conflict, "{relative}");
        }
    }
}

#[test]
fn the_record_type_alone_decides_the_role_and_only_boolean_flags_count() {
    let tmp = write_jsonl(&[
        "null",
        r#"{"type":"progress","cwd":"/project","slug":"from-progress","timestamp":"2026-03-01T00:00:00Z"}"#,
        r#"{"type":"user","role":"assistant","isMeta":"true","isSidechain":"true","message":{"content":"question"}}"#,
        r#"{"type":"human","message":{"content":"a record type no current log uses"}}"#,
        r#"{"role":"assistant","content":[{"type":"text","text":"a record without a type"}]}"#,
        r#"{"type":"user","message":"a message that is a bare string"}"#,
        r#"{"type":"assistant","message":{"content":[{"type":"text","text":"answer"}]}}"#,
        r#"{"type":"user","isMeta":true,"cwd":"/ignored","timestamp":"2020-01-01T00:00:00Z","message":{"content":"meta"}}"#,
    ]);
    let parsed = parse_checked_session(tmp.path(), Source::Claude);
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
