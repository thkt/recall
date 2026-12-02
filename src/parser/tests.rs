use std::fs;

use serde_json::json;

use super::*;

pub(super) fn write_test_jsonl(lines: &[impl AsRef<str>]) -> tempfile::NamedTempFile {
    use std::io::Write;
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    for line in lines {
        writeln!(tmp, "{}", line.as_ref()).unwrap();
    }
    tmp.flush().unwrap();
    tmp
}

pub(super) fn turns(parsed: &ParseResult) -> Vec<(Role, &str)> {
    parsed
        .messages
        .iter()
        .map(|m| (m.role, m.text.as_str()))
        .collect()
}

pub(super) fn parse_checked_session(path: &Path, source: Source) -> ParseResult {
    let parsed = parse_session_including_empty(path, source)
        .unwrap()
        .unwrap();
    let classification = parse_classification(File::open(path).unwrap(), path, source)
        .unwrap()
        .unwrap();
    assert_eq!(classification.session_id, parsed.metadata.session_id);
    assert_eq!(classification.origin, parsed.origin);
    assert_eq!(classification.diagnostics, parsed.diagnostics);
    parsed
}

pub(super) const DATED_ROLLOUT: &str =
    "rollout-2026-01-18T01-37-09-019bccd1-564a-73b3-b3b0-f6b12671ed24.jsonl";
#[test]
fn sessions_with_or_without_turns_keep_the_first_project_and_resolved_slug() {
    let root = tempfile::tempdir().unwrap();
    let codex_id = "019bccd3-8798-7e11-b1d1-c61959201d0b";
    for (source, filename, id, slug) in [
        (
            Source::Claude,
            "fallback-session-0001.jsonl",
            "fallback-session-0001",
            "fallback-ses",
        ),
        (
            Source::Codex,
            DATED_ROLLOUT,
            codex_id,
            "2026-01-18-019bccd1",
        ),
        (Source::Codex, "rollout-undated.jsonl", codex_id, "019bccd3"),
    ] {
        let path = root.path().join(filename);
        let mut body = String::new();
        for (cwd, header_id) in [
            (Value::Null, json!(id)),
            (json!(1), json!(id)),
            (json!(""), json!(id)),
            (json!(" \t "), Value::Null),
            (json!("/late"), json!(id)),
        ] {
            let header = match source {
                Source::Claude => json!({"type":"progress", "cwd":cwd}),
                Source::Codex => {
                    json!({"type":"session_meta","payload":{"id":header_id,"cwd":cwd}})
                }
            };
            body.push_str(&format!("{header}\n"));
        }
        let turn = match source {
            Source::Claude => r#"{"type":"user","message":{"content":"q"}}"#,
            Source::Codex => r#"{"type":"response_item","payload":{"role":"user","content":"q"}}"#,
        };
        for tail in ["", turn] {
            fs::write(&path, format!("{body}{tail}")).unwrap();
            let parsed = parse_checked_session(&path, source);
            assert_eq!(parsed.messages.len(), usize::from(!tail.is_empty()));
            assert_eq!(parsed.metadata.session_id, id);
            assert_eq!(parsed.metadata.slug, slug);
            assert_eq!(parsed.metadata.source, source);
            assert_eq!(parsed.metadata.project, " \t ");
        }
    }
}

fn session_time_of_a_log_whose_only_entry_carries(timestamp: &Value) -> Option<i64> {
    let line = json!({
        "type": "user",
        "timestamp": timestamp,
        "message": {"role": "user", "content": "q"},
    });
    let log = write_test_jsonl(&[line.to_string()]);
    parse_checked_session(log.path(), Source::Claude)
        .metadata
        .timestamp
}

#[test]
fn both_log_formats_keep_text_blocks_in_order_and_only_claude_collects_tool_paths() {
    let content = json!([
        {"type":"text","text":""},
        {"type":"input_text","text":"before<command-name>"},
        {"type":"tool_use","name":"Edit","input":{"file_path":"b"}},
        {"type":"text","text":"hidden</command-name>after<local-command-caveat>noise</local-command-caveat>"},
        {"type":"thinking","text":"private"},
        {"type":"tool_use","name":"Write","input":{"file_path":"a"}},
        {"type":"output_text","text":"<system-reminder>noise</system-reminder><local-command-stdout>output</local-command-stdout>"},
        {"type":"text","text":""}
    ]);
    let tools = json!([
        {"type":"tool_use","name":"Edit","input":{"file_path":"b"}},
        {"type":"tool_use","name":"NotebookEdit","input":{"notebook_path":"c"}},
        {"type":"tool_use","name":"Edit","input":{"file_path":null,"notebook_path":"invalid"}}
    ]);
    let crossed = "hello <system-reminder><command-name>hidden</system-reminder>tail</command-name><command-name>no closing tag";
    let remaining = "hello <system-reminder><command-name>no closing tag";
    let body = "beforeafter\n<local-command-stdout>output</local-command-stdout>\n";
    for (source, files) in [(Source::Claude, &["b", "a", "c"][..]), (Source::Codex, &[])] {
        let entry = |role, content: &Value| {
            match source {
                Source::Claude => json!({"type":role,"message":{"content":content}}),
                Source::Codex => {
                    json!({"type":"response_item","payload":{"role":role,"content":content}})
                }
            }
            .to_string()
        };
        let log = write_test_jsonl(&[
            entry("user", &content),
            entry("assistant", &tools),
            entry("assistant", &json!(crossed)),
        ]);
        let parsed = parse_checked_session(log.path(), source);
        assert_eq!(
            turns(&parsed),
            [(Role::User, body), (Role::Assistant, remaining)]
        );
        assert_eq!(parsed.scanned_files, files);
    }
}

#[test]
fn iso_timestamps_set_the_session_time_in_utc_milliseconds() {
    for (timestamp, expected) in [
        ("2026-03-01T00:00:00Z", 1_772_323_200_000),
        ("2026-03-01T12:30:45.123Z", 1_772_368_245_123),
        ("2026-03-01T12:30:45.5Z", 1_772_368_245_500),
        ("2026-03-01T12:30:45.12Z", 1_772_368_245_120),
    ] {
        assert_eq!(
            session_time_of_a_log_whose_only_entry_carries(&json!(timestamp)),
            Some(expected),
            "{timestamp}"
        );
    }
}

#[test]
fn invalid_timestamps_leave_the_session_without_a_time() {
    for timestamp in [
        json!("2026-03-01T12:00:00+09:00"),
        json!("2026-03-01T12:00:00+0900"),
        json!("2026-03-01T12:00:00-05:00"),
        json!("2026-03-01T12:00:00.500+09:00"),
        json!("2026-03-01T12:00:00"),
        json!(1_709_251_200_000_i64),
        Value::Null,
        json!("2026"),
        json!("2026-03-01T00:00:00Ü"),
        json!("2026/03/01T12:00:00Z"),
        json!("2026-03-01T12:00:00.5xZ"),
        json!("2026-03-01T24:00:00Z"),
        json!("2026-03-01T12:60:00Z"),
        json!("2026-03-01T12:00:60Z"),
        json!("1900-02-29T00:00:00Z"),
    ] {
        assert_eq!(
            session_time_of_a_log_whose_only_entry_carries(&timestamp),
            None,
            "{timestamp}"
        );
    }
}

#[test]
fn stored_role_names_map_back_to_roles() {
    assert_eq!(Role::from_db("user"), Some(Role::User));
    assert_eq!(Role::from_db("assistant"), Some(Role::Assistant));
    assert_eq!(Role::from_db("system"), None);
    assert_eq!(Role::from_db(""), None);
    assert_eq!(Role::from_db("USER"), None);
}

#[test]
fn every_source_round_trips_through_its_stored_name() {
    use clap::ValueEnum;
    for &variant in Source::value_variants() {
        assert_eq!(Source::from_db(variant.as_str()), Some(variant));
    }
    assert_eq!(Source::from_db("gemini"), None);
    assert_eq!(Source::from_db(""), None);
    assert_eq!(Source::from_db("Claude"), None);
}

#[test]
fn a_bad_line_counts_once_and_leaves_prior_evidence_intact_for_both_readers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sample.jsonl");
    for (source, first, other) in [
        (
            Source::Claude,
            r#"{"type":"user","sessionId":"sample","isSidechain":true}"#,
            r#"{"type":"assistant","sessionId":"other"}"#,
        ),
        (
            Source::Codex,
            r#"{"type":"session_meta","payload":{"id":"sample","source":{"internal":"guardian"}}}"#,
            r#"{"type":"session_meta","payload":{"id":"other"}}"#,
        ),
    ] {
        let mixed = [
            b"{bad\n\xff\n{bad\n\xff\n".as_slice(),
            other.as_bytes(),
            b"\n{\"type\":",
        ]
        .concat();
        for (tail, errors, conflict) in [
            (
                b"{\"type\":\"progress\"}\n \t\r\n".as_slice(),
                [0, 0, 0],
                false,
            ),
            (b"{\"type\":\"progress\"}", [0, 0, 0], false),
            (b"{\"type\":", [0, 0, 1], false),
            (b"{\"type\":\n", [1, 0, 0], false),
            (b"{broken", [1, 0, 0], false),
            (b"{bad\n", [1, 0, 0], false),
            (b"\xff\n", [0, 1, 0], false),
            (b"\xff", [0, 1, 0], false),
            (b"{\"text\":\"\xe3\x81", [0, 0, 1], false),
            (b"{\"text\":\"\xe3\x81\n", [0, 1, 0], false),
            (other.as_bytes(), [0, 0, 0], true),
            (&mixed, [2, 2, 1], true),
        ] {
            for prefix in ["", first] {
                let bytes = if prefix.is_empty() {
                    tail.to_vec()
                } else {
                    [prefix.as_bytes(), b"\n", tail].concat()
                };
                fs::write(&path, bytes).unwrap();
                let parsed = parse_checked_session(&path, source);
                let d = parsed.diagnostics;
                assert_eq!(
                    [
                        d.invalid_json_lines,
                        d.invalid_utf8_lines,
                        d.incomplete_tail_lines
                    ],
                    errors,
                    "{source} {tail:?}"
                );
                assert_eq!(parsed.origin.has_records, !prefix.is_empty() || conflict);
                assert_eq!(
                    parsed.origin.identity_conflict, conflict,
                    "{source} {tail:?}"
                );
                assert_eq!(
                    parsed.origin.automated(),
                    !prefix.is_empty() && !conflict,
                    "{source} {tail:?}"
                );
            }
        }
    }
}
