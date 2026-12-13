use super::*;

const QUOTE: &str = "印刷費を抑えるため珊瑚を採用した。";

fn score(events: &[Event], answers: &Value) -> Result<Value> {
    let mut trace = Vec::new();
    for event in events {
        serde_json::to_writer(&mut trace, event)?;
        trace.push(b'\n');
    }
    score_trace(trace.as_slice(), answers)
}

fn shown(text: &str) -> Event {
    Event {
        task: "1".into(),
        args: vec!["show".into(), "s17".into()],
        ns: 1_000_000,
        code: 0,
        stdout: json!({"data":{"session_id":"s17","messages":[{"text":text}]}}).to_string(),
        stderr: String::new(),
    }
}

#[test]
fn interleaved_calls_include_failures_and_round_time_per_task() {
    let event = Event {
        ns: 3_000,
        ..shown(QUOTE)
    };
    let bytes = event.stdout.len() + "失敗".len();
    let chars = event.stdout.chars().count() + 2;
    let search = Event {
        task: "8".into(),
        args: vec!["search".into(), "フユキ".into()],
        ns: 6_000,
        stdout: "[]".into(),
        ..shown(QUOTE)
    };
    let error = Event {
        code: 64,
        stdout: String::new(),
        stderr: "失敗".into(),
        ns: 3_000,
        ..shown(QUOTE)
    };
    let report = score(&[event, search, error], &json!({"1":["珊瑚","s17",QUOTE]})).unwrap();
    let empty = json!({"correct":false,"supported":false,"search":0,"show":0,"errors":0,"chars":0,"bytes":0,"ms":0.0});
    assert_eq!(
        report,
        json!({
            "correct":1,"supported":1,"search":1,"show":2,"errors":1,"chars":chars+2,"bytes":bytes+2,"ms":0.02,
            "tasks": {
                "1":{"correct":true,"supported":true,"search":0,"show":2,"errors":1,"chars":chars,"bytes":bytes,"ms":0.01},
                "2":empty,"3":empty,"4":empty,"5":empty,"6":empty,"7":empty,"9":empty,"10":empty,
                "8":{"correct":false,"supported":false,"search":1,"show":0,"errors":0,"chars":2,"bytes":2,"ms":0.01}
            }
        })
    );
}

#[test]
fn evidence_requires_a_successful_call_for_this_task_and_session() {
    let reply = json!({"1":["珊瑚","s17",QUOTE]});
    let excerpt = Event {
        args: vec!["search".into(), "キリカ".into()],
        stdout: json!({"data":{"results":[{"session_id":"s17","excerpt":QUOTE}]}}).to_string(),
        ..shown(QUOTE)
    };
    assert_eq!(score(&[excerpt], &reply).unwrap()["supported"], 0);
    let marked = QUOTE.replace("珊瑚", "**珊瑚**");
    assert_eq!(
        score(&[shown(QUOTE)], &json!({"1":["珊瑚","s17",marked]})).unwrap()["supported"],
        0
    );
    assert_eq!(score(&[], &reply).unwrap()["supported"], 0);
    for event in [
        shown("印刷費を抑えるため**珊瑚**を採用した..."),
        Event {
            args: vec!["search".into(), "キリカ".into()],
            ..shown(QUOTE)
        },
        Event {
            code: 64,
            ..shown(QUOTE)
        },
        Event {
            task: "2".into(),
            ..shown(QUOTE)
        },
        Event {
            stdout: "Usage: recall search".into(),
            ..shown(QUOTE)
        },
        Event {
            stdout: shown(QUOTE).stdout.replace("s17", "s18"),
            ..shown(QUOTE)
        },
    ] {
        let report = score(&[event], &reply).unwrap();
        assert_eq!(report["correct"], 1);
        assert_eq!(report["supported"], 0);
    }
    for answer in [
        ["藍色", "s17", QUOTE],
        ["珊瑚", "s17", "採用"],
        ["珊瑚", "s18", QUOTE],
    ] {
        assert_eq!(
            score(&[shown(QUOTE)], &json!({"1":answer})).unwrap()["supported"],
            0
        );
    }
}

#[test]
fn show_must_contain_the_entire_citation_in_one_message() {
    let full = format!("前文。{QUOTE}");
    let reply = json!({"1":["珊瑚","s17",full]});
    for (session, texts, expected) in [
        ("s17", vec![full.as_str()], 1),
        ("s18", vec![full.as_str()], 0),
        ("s17", vec![QUOTE], 0),
        ("s17", vec!["前文。", QUOTE], 0),
    ] {
        let messages: Vec<_> = texts.iter().map(|text| json!({"text":text})).collect();
        let event = Event {
            args: vec!["show".into(), session.into()],
            stdout: json!({"data":{"session_id":session,"messages":messages}}).to_string(),
            ..shown(QUOTE)
        };
        assert_eq!(score(&[event], &reply).unwrap()["supported"], expected);
    }
}

#[test]
fn rejects_empty_unknown_or_malformed_answers() {
    for answers in [
        json!({}),
        json!([]),
        json!({"0":["a","b","c"]}),
        json!({"1":"abc"}),
        json!({"1":["a","b"]}),
        json!({"1":["a","b",1]}),
    ] {
        assert!(score(&[], &answers).is_err());
    }
}

#[test]
fn restricts_commands_to_the_synthetic_index() {
    for command in ["search", "show"] {
        let args = vec![command.to_owned(), "abc".to_owned()];
        assert!(allowed("6", &args));
        assert!(allowed("10", &args));
        assert!(!allowed("11", &args));
        for option in ["--db-path", "--model-manifest=other"] {
            let mut changed = args.clone();
            changed.push(option.into());
            assert!(!allowed("1", &changed));
        }
    }
    assert!(!allowed("1", &["index".into()]));
    assert!(!allowed("1", &[]));
}

#[test]
fn fresh_index_keeps_the_corpus_and_records_only_executed_commands() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("run");
    let binary = dir.path().join("fixture");
    fs::write(
        &binary,
        r#"#!/bin/sh
set -eu
test "$1" = "--json"
test "$HOME" = "$PWD" || test "$HOME" -ef "$PWD"
test "$RECALL_DB" = "$HOME/index.db"
test "$RECALL_CLAUDE_DIR" = "$HOME/input"
test "$RECALL_CODEX_DIR" = "$HOME/codex"
test "$RECALL_MODEL_DIR" = "$HOME/empty"
case "$2" in
index) echo '{"data":{"observations":{"counts":{"sessions_stored":21}}}}' ;;
search) echo '{"data":{"results":[]}}' ;;
show) echo 'missing' >&2; exit 64 ;;
esac
"#,
    )
    .unwrap();
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();
    init(&root, binary.to_str().unwrap()).unwrap();
    fs::remove_file(&binary).unwrap();
    let logs = root.join("input");
    assert_eq!(fs::read_dir(&logs).unwrap().count(), 16);
    for task in &TASKS[..6] {
        let input = fs::read_to_string(logs.join(format!("{}.jsonl", task.session))).unwrap();
        let turns: Vec<Value> = input
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0]["type"], "user");
        assert_eq!(turns[1]["type"], "assistant");
        assert!(
            turns[1]["message"]["content"]
                .as_str()
                .unwrap()
                .contains(task.fact)
        );
    }
    let paraphrase = fs::read_to_string(logs.join("s73.jsonl")).unwrap();
    assert!(!paraphrase.contains("返金") && !paraphrase.contains("日数"));
    assert!(paraphrase.contains(TASKS[9].fact));
    let read = |id| fs::read_to_string(root.join(format!("codex/rollout-{id}.jsonl"))).unwrap();
    let revised = read("s63");
    assert!(revised.lines().nth(2).unwrap().contains("火曜日で決定"));
    assert!(revised.lines().count() > 13);
    assert!(revised.lines().last().unwrap().contains(TASKS[6].fact));
    let earlier = read("s51");
    let later = read("s52");
    assert!(earlier.contains("18時") && later.contains(TASKS[7].fact));
    let date = |log: &str| {
        serde_json::from_str::<Value>(log.lines().next().unwrap()).unwrap()["timestamp"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    assert!(date(&earlier) < date(&later));
    let old = read("s71");
    let new = read("s72");
    assert!(date(&old) < date(&new));
    assert!(old.contains("若葉") && old.contains("木立に改名した"));
    assert!(old.contains("K-47") && new.contains("K-47"));
    assert!(!new.contains("若葉") && new.contains("木立") && new.contains(TASKS[8].fact));
    let run = |args: &[&str]| {
        invoke(
            &root,
            "1".into(),
            args.iter().map(|arg| (*arg).to_owned()).collect(),
        )
    };
    assert!(run(&["search", "--db-path", "override"]).is_err());
    assert_eq!(run(&["search", "キリカ"]).unwrap().code, 0);
    assert_eq!(run(&["show", "missing"]).unwrap().code, 64);
    assert!(init(&root, binary.to_str().unwrap()).is_err());
    let trace = fs::read_to_string(root.join("trace.jsonl")).unwrap();
    let events: Vec<Event> = trace
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].args, ["search", "キリカ"]);
    assert_eq!(events[0].stdout, "{\"data\":{\"results\":[]}}\n");
    assert_eq!(events[1].stderr, "missing\n");
    assert_eq!(events[1].code, 64);
}

#[test]
fn prompt_gives_the_evaluator_only_the_questions_and_retrieval_instructions() {
    let text = prompt(Path::new("/tmp/agent cli"), Path::new("/tmp/it's mine")).unwrap();
    for command in ["search '語'", "show セッションID"] {
        assert!(
            text.lines()
                .any(|line| line
                    == format!("'/tmp/agent cli' '/tmp/it'\\''s mine' 問番号 {command}"))
        );
    }
    assert!(text.contains(r#"{"1":["答え","セッションID","根拠の一文"]}"#));
    assert!(text.contains("inspect"));
    assert!(text.contains("会話全体"));
    assert!(text.contains("訂正"));
    assert!(text.contains("撤回"));
    assert!(text.contains("新名称"));
    assert!(text.contains("同義語"));
    assert!(text.contains("--limit 20"));
    assert!(!text.contains("trace.jsonl"));
    for t in &TASKS {
        let line = format!("{}. {}", t.id, t.question);
        assert_eq!(text.lines().filter(|&s| s == line).count(), 1);
        assert!(!text.contains(t.session));
        assert!(!text.contains(t.fact));
        if t.answer != "未決定" {
            assert!(!text.contains(t.answer));
        }
    }
}

#[test]
fn help_covers_the_run_and_scoring_instructions() {
    for step in [
        "init target/debug/recall",
        r#"target/debug/examples/agent "$run" prompt"#,
        "score < answers.json",
        "trace.jsonl",
        "correct",
        "supported",
        "errors",
        "chars",
        "bytes",
        "ms",
        "新しい会話",
    ] {
        assert!(HELP.contains(step), "{step}");
    }
}
