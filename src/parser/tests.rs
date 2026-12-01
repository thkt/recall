use std::fs;

use serde_json::json;

use super::*;

pub(super) fn write_test_jsonl(lines: &[&str]) -> tempfile::NamedTempFile {
    use std::io::Write;
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    for line in lines {
        writeln!(tmp, "{}", line).unwrap();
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

fn claude_session(lines: &[String]) -> ParseResult {
    let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
    let file = write_test_jsonl(&lines);
    parse_session_including_empty(file.path(), Source::Claude)
        .unwrap()
        .unwrap()
}

fn user_line(content: &str) -> String {
    json!({"type": "user", "message": {"role": "user", "content": content}}).to_string()
}

fn session_time_of_a_log_whose_only_entry_carries(timestamp: &Value) -> Option<i64> {
    let line = json!({
        "type": "user",
        "timestamp": timestamp,
        "message": {"role": "user", "content": "q"},
    });
    claude_session(&[line.to_string()]).metadata.timestamp
}

#[test]
fn noise_tags_are_removed_from_messages_but_command_output_and_plain_text_stay() {
    let session = claude_session(&[
        user_line("before<command-name>/clear</command-name>after"),
        user_line("start<local-command-caveat>Caveat: some warning</local-command-caveat>end"),
        user_line("hello<system-reminder>internal instructions</system-reminder>world"),
        user_line("prefix<local-command-stdout>output data</local-command-stdout>suffix"),
        user_line("hello world"),
        user_line("<command-name>no closing tag"),
    ]);

    assert_eq!(
        session
            .messages
            .iter()
            .map(|m| m.text.as_str())
            .collect::<Vec<_>>(),
        [
            "beforeafter",
            "startend",
            "helloworld",
            "prefix<local-command-stdout>output data</local-command-stdout>suffix",
            "hello world",
            "<command-name>no closing tag",
        ]
    );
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
