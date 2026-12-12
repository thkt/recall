use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};
use tempfile::TempDir;

#[path = "support/permissions.rs"]
mod permissions;

#[path = "support/index_directory.rs"]
mod index_directory;
use index_directory::{READ_ONLY_DIR_NOTE, listing};

#[path = "support/doctor_report.rs"]
mod doctor_report;

#[path = "support/index_counts.rs"]
mod counts;
use counts::{
    AUTOMATED_EXCLUDED_NOTE, INCOMPLETE_RESULTS_NOTE,
    MISSING_MODEL_STDERR as MODEL_NOT_INSTALLED_STDERR, MODEL_NOT_INSTALLED_NOTE,
    ONE_SESSION_PARSED_AND_CHUNKED, completed_counts, index_report, status_report,
};

#[path = "support/claude.rs"]
mod claude;
use claude::{question, user_line};

#[path = "support/cli.rs"]
mod cli;
use cli::{json_output, outcome, output_at, write_sessions};

fn recall(dir: &Path) -> Command {
    cli::isolated_cli(dir, "recall.db", "no-model")
}

fn fixture_db(dir: &Path) -> rusqlite::Connection {
    rusqlite::Connection::open(dir.join("recall.db")).unwrap()
}

#[track_caller]
fn fixture_sql(dir: &Path, sql: &str) {
    fixture_db(dir).execute_batch(sql).unwrap();
}

#[track_caller]
fn successful_stderr(cmd: &mut Command) -> String {
    let (stdout, stderr) = output_at(cmd, 0);
    assert!(stdout.is_empty(), "{cmd:?}: {stdout}");
    stderr
}

#[track_caller]
fn checked_json(cmd: &mut Command, data: &Value, notes: &[&str]) -> String {
    let (envelope, stderr) = json_output(cmd);
    let degraded = notes.iter().any(|&note| note != AUTOMATED_EXCLUDED_NOTE);
    assert_eq!(
        envelope,
        json!({"data":data, "degraded":degraded, "notes":notes}),
        "{cmd:?}"
    );
    stderr
}

#[track_caller]
fn assert_clean_json(cmd: &mut Command, data: &Value) {
    let stderr = checked_json(cmd, data, &[]);
    assert!(stderr.is_empty(), "{cmd:?}: {stderr}");
}

#[track_caller]
fn assert_text(cmd: &mut Command, code: i32, stdout: &str, stderr: &str) {
    let (output, errors) = output_at(cmd, code);
    assert_eq!(output, stdout, "{cmd:?}");
    assert_eq!(errors, stderr, "{cmd:?}");
}

const NO_SESSIONS_INDEXED: &str = "No sessions indexed. Run `recall index` first.\n";

fn database_not_found(db: &Path) -> String {
    format!(
        "database not found at {}\nrun `recall index` to create the index.\n",
        db.display()
    )
}

const NO_QUERY: &str = "A search query is required. Usage: recall search \"query\" or recall index";
const ONLY_CURRENT_WITHOUT_A_SESSION_ID: &str = "error: --only-current requires CLAUDE_CODE_SESSION_ID; run recall from inside a Claude Code session\n";

#[test]
fn parse_errors_and_help_keep_their_streams_even_in_json_mode() {
    let dir = TempDir::new().unwrap();
    use itertools::Itertools;
    use sha2::{Digest, Sha256};
    const HELP_SHA256: &str = "89b17d5b7455eaee799d0b957f08f3e390560e77a539a83d5e444bc8f8cd1682";
    let db = dir.path().join("recall.db");
    for (flags, usage) in [(&[][..], "[OPTIONS] [COMMAND]"), (&["--json"], "--json")] {
        let unknown = format!(
            "error: unexpected argument '--no-such-flag' found\n\nUsage: recall {usage}\n\nFor more information, try '--help'.\n"
        );
        let (help, stderr) = output_at(recall(dir.path()).args(flags).arg("--help"), 0);
        assert!(stderr.is_empty(), "{stderr}");
        let path = db.to_str().unwrap();
        assert_eq!(help.matches(path).count(), 1, "{help}");
        let digest = Sha256::digest(help.replace(path, "test-index.db"));
        let hex = format!("{:02x}", digest.iter().format(""));
        assert_eq!(hex, HELP_SHA256, "{help}");
        assert_text(
            recall(dir.path()).args(flags).arg("--no-such-flag"),
            64,
            "",
            &unknown,
        );
    }
}

#[test]
fn removed_model_server_and_gpu_options_are_rejected_as_usage_errors() {
    let dir = TempDir::new().unwrap();
    for (args, error) in [
        (
            &["model", "serve"][..],
            "error: unrecognized subcommand 'serve'\n",
        ),
        (
            &["index", "--token-budget", "2048"],
            "error: unexpected argument '--token-budget' found\n",
        ),
        (
            &["rebuild", "--forward-pause-ms", "700"],
            "error: unexpected argument '--forward-pause-ms' found\n",
        ),
    ] {
        let (stdout, stderr) = output_at(recall(dir.path()).args(args), 64);
        assert!(stdout.is_empty(), "{args:?}: {stdout}");
        assert!(stderr.starts_with(error), "{args:?}: {stderr}");
    }
}

fn assert_preview(cmd: &mut Command, rows: &[(&str, &str, &str)], diagnostic: &str) {
    let classified = rows.len();
    let automated = rows
        .iter()
        .filter(|(_, label, _)| *label == "automated")
        .count();
    let interactive = classified - automated;
    let mut text = String::new();
    for (id, label, excerpt) in rows {
        text.push_str(&format!("{id} [{label}] {excerpt}\n"));
    }
    text.push_str(&format!("dry-run: {classified} session(s) would be classified ({automated} automated, {interactive} interactive)\n"));
    let data = json!({"automated":automated,"classified":classified,"dry_run":true,"interactive":interactive});
    assert_read(cmd.arg("--dry-run"), (data, text), &[], diagnostic, None);
}

#[test]
fn read_commands_report_a_missing_database_without_creating_it() {
    let dir = TempDir::new().unwrap();
    let model_dir = TempDir::new().unwrap();
    let manifest = setup_cached_default_model(model_dir.path());
    for (file, all) in [("recall.db", false), ("absent/nested/recall.db", true)] {
        let db = dir.path().join(file);
        let command = || cli::isolated_cli(dir.path(), file, "no-model");
        let hint = database_not_found(&db);
        assert_text(command().arg("doctor"), 0, "", &hint);
        assert_eq!(
            json_output(command().arg("doctor")),
            (doctor_report::no_index_report(), hint.clone())
        );
        for cached in [false, true] {
            let mut status = command();
            if cached {
                status
                    .env("RECALL_MODEL_DIR", model_dir.path())
                    .arg("--model-manifest")
                    .arg(&manifest);
            }
            assert_read(
                status.arg("status"),
                (status_report([0, 0, 0], cached).0, ""),
                &[],
                &hint,
                None,
            );
            assert!(listing(dir.path()).is_empty());
        }
        assert_text(
            command().args(["show", "deadbeef"]),
            64,
            "",
            "error: Database not found. Run `recall index` first.\n",
        );
        assert!(listing(dir.path()).is_empty());
        for args in [&["search", "anything"][..], &["someword"]] {
            assert_empty_search(command().args(args), None, "");
            assert!(listing(dir.path()).is_empty());
        }
        let mut preview = recall(dir.path());
        preview.arg("--db-path").arg(&db).arg("classify");
        if all {
            preview.arg("--all");
        }
        assert_preview(&mut preview, &[], "");
        assert!(listing(dir.path()).is_empty());
    }
}

#[test]
fn status_uses_the_explicit_environment_or_model_specific_default_database() {
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    let manifest = setup_cached_default_model(root);
    for custom in [false, true] {
        let command = || {
            let mut cmd = recall(root);
            cmd.current_dir(root).env("HOME", root);
            if custom {
                cmd.arg("--model-manifest").arg(&manifest);
            }
            cmd
        };
        let db = root.join(if custom { "custom.db" } else { "recall.db" });
        successful_stderr(command().env("RECALL_DB", &db).arg("index"));
        let identity: String = rusqlite::Connection::open(&db)
            .unwrap()
            .query_row("SELECT fingerprint FROM embedding_identity", [], |row| {
                row.get(0)
            })
            .unwrap();
        let suffix = Path::new("recall/indexes").join(identity).join("recall.db");
        let local = root.join(".local/share").join(&suffix);
        let xdg = root.join("xdg");
        for (base, expected) in [
            (None, &local),
            (Some(Path::new("")), &local),
            (Some(Path::new("relative")), &local),
            (Some(&xdg), &xdg.join(suffix)),
        ] {
            let mut cmd = command();
            cmd.env_remove("RECALL_DB").env_remove("XDG_DATA_HOME");
            if let Some(base) = base {
                cmd.env("XDG_DATA_HOME", base);
            }
            assert_text(cmd.arg("status"), 0, "", &database_not_found(expected));
            assert!(!expected.exists());
        }
        let (_, status) = status_report([0, 0, 0], false);
        let expected = format!("{status}DB: {}\n", db.display());
        assert_text(
            command()
                .env("RECALL_DB", &db)
                .args(["status", "--verbose"]),
            0,
            &expected,
            "",
        );
        assert_text(
            command()
                .env("RECALL_DB", &db)
                .args(["status", "--db-path", "override.db"]),
            0,
            "",
            &database_not_found(Path::new("override.db")),
        );
    }
}

fn indexed(sessions: &[(&str, &str)]) -> TempDir {
    let dir = TempDir::new().unwrap();
    index_claude_sessions(dir.path(), sessions);
    dir
}

fn search_matches(rows: &[(&str, u8)], excerpt: &str) -> (Value, String) {
    dated_search_matches(
        rows.iter()
            .map(|&(id, chunk)| (id, chunk, "2026-03-01", 1_772_323_200_000)),
        excerpt,
    )
}

fn dated_search_matches<'a>(
    rows: impl ExactSizeIterator<Item = (&'a str, u8, &'a str, i64)>,
    excerpt: &str,
) -> (Value, String) {
    let hits = rows.map(|(id, chunk, date, timestamp)| claude::ExpectedHit {
        id,
        slug: id,
        chunk: Some(i64::from(chunk)),
        date,
        timestamp,
    });
    claude::search_results("proj", excerpt, hits)
}

const SHOW_S1: &str = "# s1
- session_id: s1
- date: 2026-03-01
- project: /proj
- source: claude

## [user]
hello world recall

";

fn show_s1() -> Value {
    json!({
        "messages": [{"role": "user", "text": "hello world recall"}],
        "project": "/proj",
        "session_id": "s1",
        "slug": "s1",
        "source": "claude",
        "timestamp": 1_772_323_200_000_i64,
    })
}

#[track_caller]
fn assert_warnings(stderr: &str, notes: &[String]) {
    let warnings: Vec<_> = stderr
        .lines()
        .filter_map(|line| line.strip_prefix("warning: "))
        .collect();
    assert_eq!(warnings, notes, "{stderr}");
}

#[track_caller]
fn check_index_report(
    dir: &Path,
    command: &str,
    counts: &[(&str, u64)],
    diagnostics: &[Value],
    notes: &[String],
) -> String {
    let (mut envelope, stderr) = json_output(recall(dir).arg(command));
    counts::remove_stage_timings(&mut envelope);
    assert_warnings(&stderr, notes);
    assert_eq!(
        stderr.matches(MODEL_NOT_INSTALLED_STDERR).count(),
        1,
        "{stderr}"
    );
    let notes: Vec<_> = [counts::MISSING_MODEL_NOTE]
        .into_iter()
        .chain(notes.iter().map(String::as_str))
        .collect();
    let mut expected = index_report(counts, &notes);
    expected["data"]["parse_diagnostics"] = diagnostics.into();
    assert_eq!(envelope, expected, "{command} in {dir:?}");
    stderr
}

#[track_caller]
fn assert_read(
    cmd: &mut Command,
    (data, text): (Value, impl AsRef<str>),
    notes: &[Option<&str>],
    diagnostic: &str,
    trace: Option<&str>,
) {
    let notes: Vec<_> = notes.iter().copied().flatten().collect();
    let model_stderr = if notes.contains(&MODEL_NOT_INSTALLED_NOTE) {
        MODEL_NOT_INSTALLED_STDERR
    } else {
        ""
    };
    let note_lines: String = notes
        .iter()
        .filter(|&&note| note != MODEL_NOT_INSTALLED_NOTE)
        .map(|note| format!("note: {note}\n"))
        .collect();
    let check_stderr = |mut actual: String, suffix: &str| {
        assert!(actual.ends_with(suffix), "{actual}");
        if let Some(expected) = trace {
            let line = actual
                .split_inclusive('\n')
                .find(|line| line.contains(expected))
                .expect(expected);
            actual = actual.replacen(line, "", 1);
        }
        assert_eq!(actual, format!("{diagnostic}{model_stderr}{suffix}"));
    };
    let (stdout, stderr) = output_at(cmd, 0);
    assert_eq!(stdout, text.as_ref(), "{cmd:?}");
    check_stderr(stderr, &note_lines);
    let stderr = checked_json(cmd, &data, &notes);
    check_stderr(stderr, "");
}

#[test]
fn read_commands_preserve_data_and_distinguish_stale_snapshots_from_foreign_indexes() {
    let dir = indexed(S1);
    let path = dir.path();
    let check = |stale: bool, foreign: bool| {
        let stale_note = stale.then_some(READ_ONLY_DIR_NOTE);
        let mismatch = foreign.then_some(FOREIGN_IDENTITY_NOTE);
        let search_note = mismatch.or(Some(MODEL_NOT_INSTALLED_NOTE));
        for (args, output, notes) in [
            (
                &["show", "s1"][..],
                (show_s1(), SHOW_S1.into()),
                [stale_note, None],
            ),
            (
                &["search", "hello"],
                search_matches(&[("s1", 1)], "hello world recall"),
                [search_note, stale_note],
            ),
            (
                &["status"],
                status_report([1, 1, 0], false),
                [stale_note, mismatch],
            ),
        ] {
            assert_read(recall(path).args(args), output, &notes, "", None);
        }
        if !foreign {
            let mut doctor = doctor_report::healthy_report(false);
            doctor["data"]["healthy"] = json!(!stale);
            let text = doctor_report::report_text(&doctor);
            assert_read(
                recall(path).args(["doctor"]),
                (doctor["data"].clone(), text),
                &[stale_note],
                MODEL_NOT_INSTALLED_STDERR,
                None,
            );
        }
    };
    check(false, false);
    leave_uncheckpointed_wal(path);
    assert_clean_json(recall(path).args(["show", "s1"]), &show_s1());
    assert_read_only_modes(path, |stale| check(stale, false));

    fixture_sql(
        path,
        "UPDATE embedding_identity SET fingerprint = 'another model'",
    );
    let db = path.join("recall.db");
    let before = fs::read(&db).unwrap();
    check(false, true);
    let (stdout, stderr) = output_at(recall(path).arg("rebuild"), 65);
    assert!(stdout.is_empty(), "{stdout}");
    assert!(stderr.ends_with("error: index embedding identity mismatch; use a separate --db-path for this model or select the matching --model-manifest\n"), "{stderr}");
    fixture_sql(dir.path(), "PRAGMA wal_checkpoint(TRUNCATE)");
    assert!(fs::read(&db).unwrap() == before);
    with_stale_snapshot(path, || check(true, true));
}

#[test]
fn the_inspect_command_from_search_opens_the_matching_message_window() {
    let dir = indexed(S1);
    let (search, _) = json_output(recall(dir.path()).args(["search", "hello"]));
    let hint = search["data"]["results"][0]["inspect"].as_str().unwrap();
    let args = hint.strip_prefix("recall ").unwrap().split_whitespace();
    let mut expected = show_s1();
    expected["chunk"] = 1.into();
    expected["window"] = 3.into();
    expected["messages"][0]["rowid"] = 1.into();
    expected["messages"][0]["in_chunk"] = true.into();
    assert_clean_json(recall(dir.path()).args(args), &expected);
}

#[test]
fn a_closed_output_pipe_exits_zero_and_an_unwritable_stdout_exits_74() {
    use std::io::pipe;
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixDatagram;

    let dir = TempDir::new().unwrap();
    let (reader, writer) = pipe().unwrap();
    drop(reader);
    let manifest_to = |fd: OwnedFd| {
        outcome(
            recall(dir.path())
                .args(["model", "manifest", "--json"])
                .stdout(fd),
        )
    };
    let (code, _, stderr) = manifest_to(writer.into());
    assert_eq!((code, stderr.as_str()), (Some(0), ""));
    let (code, _, stderr) = manifest_to(UnixDatagram::unbound().unwrap().into());
    assert_eq!(code, Some(74));
    let report: Value = serde_json::from_str(&stderr).unwrap();
    assert_eq!(report["error"]["code"], "IO_ERROR");
    assert_eq!(report["error"]["retryable"], false);
    assert!(
        report["error"]["message"]
            .as_str()
            .unwrap()
            .starts_with("failed to write output: ")
    );
}

#[test]
fn usage_errors_keep_their_messages_and_hints_in_text_and_json() {
    let dir = TempDir::new().unwrap();
    let check = |args: &[&str], message: &str| {
        let quoted = serde_json::to_string(message).unwrap();
        let json = format!(
            "{{\"error\":{{\"code\":\"USAGE_ERROR\",\"message\":{quoted},\"next_step\":\"See `recall --help`; if the index is missing, run `recall index` first.\",\"retryable\":false}}}}\n"
        );
        assert_text(
            recall(dir.path()).args(args),
            64,
            "",
            &format!("error: {message}\n"),
        );
        assert_text(recall(dir.path()).args(args).arg("--json"), 64, "", &json);
    };
    check(&[], NO_QUERY);
    drop(fixture_db(dir.path()));
    check(
        &["show", "deadbeef"],
        "Database not found. Run `recall index` first.",
    );
    index_claude_sessions(
        dir.path(),
        &[("ab-2", SESSION_LINE), ("ab-1", SESSION_LINE)],
    );
    check(&["show", "absent"], "No session found matching 'absent'");
    check(
        &["show", "ab"],
        "Multiple sessions match 'ab':\n  ab-1  ab-1\n  ab-2  ab-2\nNarrow the session ID prefix to match exactly one session",
    );
}

#[test]
fn index_reports_empty_new_unchanged_and_rebuilt_sessions_without_a_model() {
    let dir = TempDir::new().unwrap();

    let stderr = check_index_report(&dir.path().join("empty"), "index", &[], &[], &[]);
    let mut lines = stderr.lines();
    assert_eq!(
        lines.next(),
        Some("index: total: started (not yet complete)")
    );
    assert_eq!(lines.next_back(), Some(counts::MISSING_MODEL_NOTE));
    let summary = lines
        .next_back()
        .unwrap()
        .strip_prefix("index: observations: ")
        .unwrap();
    let observations: Value = serde_json::from_str(summary).unwrap();
    assert_eq!(observations["counts"], completed_counts(&[], true));
    write_sessions(dir.path(), S1);

    let first = index_stderr(dir.path());
    for stage in ["\nCreated 1 chunks\n", "\nindex: chunking: started"] {
        assert_in_order(&first, "\nIndexed 1 sessions in ", stage);
    }
    let second = index_stderr(dir.path());
    assert_in_order(
        &second,
        "\n1 sessions up to date\n",
        "\nChunks up to date\n",
    );
    check_index_report(
        dir.path(),
        "rebuild",
        ONE_SESSION_PARSED_AND_CHUNKED,
        &[],
        &[],
    );
}

fn setup_cached_default_model(root: &Path) -> PathBuf {
    let mut spec = cli::manifest(&mut recall(root));
    fs::write(root.join("model.safetensors"), b"fixture weights").unwrap();
    fs::write(root.join("tokenizer.json"), b"{}").unwrap();
    spec["model_sha256"] =
        "b1f2d7508debd778f79180c77933f21cd9017f8be97d08e54c4554e71852bd2e".into();
    spec["tokenizer_sha256"] =
        "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a".into();
    let path = root.join("manifest.json");
    fs::write(&path, serde_json::to_vec(&spec).unwrap()).unwrap();
    path
}

#[test]
fn current_session_and_day_filters_choose_the_results_and_diagnostics() {
    const NO_EFFECT: &str =
        "warning: --exclude-current has no effect: CLAUDE_CODE_SESSION_ID is not set\n";
    let dir = TempDir::new().unwrap();
    for indexed in [false, true] {
        if indexed {
            index_claude_sessions(dir.path(), &[("s1", SESSION_LINE), ("s2", SESSION_LINE)]);
        }
        for current in [Some("s1"), Some(" s1 "), None, Some("  "), Some("\u{3000}")] {
            let blank = !matches!(current, Some("s1" | " s1 "));
            let both = &[("s1", 1), ("s2", 2)][..];
            for (flag, matching, unmatched) in [
                (None, &both[1..], both),
                (Some("--exclude-current"), &both[1..], both),
                (Some("--include-current"), both, both),
                (Some("--only-current"), &both[..1], &[]),
            ] {
                let mut cmd = recall(dir.path());
                cmd.args(["search", "hello"]).args(flag);
                if let Some(id) = current {
                    cmd.env("CLAUDE_CODE_SESSION_ID", id);
                }
                if blank && flag == Some("--only-current") {
                    assert_text(&mut cmd, 64, "", ONLY_CURRENT_WITHOUT_A_SESSION_ID);
                    continue;
                }
                let warning = if blank && flag == Some("--exclude-current") {
                    NO_EFFECT
                } else {
                    ""
                };
                let hits = if current == Some("s1") {
                    matching
                } else {
                    unmatched
                };
                if indexed {
                    let results = search_matches(hits, "hello world recall");
                    assert_read(
                        &mut cmd,
                        results,
                        &[Some(MODEL_NOT_INSTALLED_NOTE)],
                        warning,
                        None,
                    );
                } else {
                    assert_empty_search(&mut cmd, None, warning);
                }
            }
        }
    }
    fixture_sql(
        dir.path(),
        "UPDATE sessions SET timestamp=NULL WHERE session_id='s2'",
    );
    for days in [
        "106751991167",
        "106751991168",
        "106751991169",
        "213503982335",
        "9223372036854775807",
    ] {
        assert_keyword_search(
            recall(dir.path()).args(["search", "hello", "--days", days]),
            search_matches(&[("s1", 1)], "hello world recall"),
            None,
        );
    }
}

#[test]
fn classify_reports_and_dry_run_previews() {
    let dir = indexed(&[
        ("s1", &question("<command-message>clear</command-message>")),
        (
            "human",
            r#"{"type":"user","message":{"role":"user","content":"hello"}}"#,
        ),
    ]);
    fixture_sql(
        dir.path(),
        "UPDATE sessions SET session_type = CASE WHEN session_id = 's1' THEN 'interactive' END",
    );
    assert_clean_json(
        recall(dir.path()).arg("classify"),
        &json!({"automated":0,"classified":1,"interactive":1,"dry_run":false}),
    );
    assert_preview(
        recall(dir.path()).args(["classify", "--all"]),
        &[
            ("human", "interactive", "hello"),
            (
                "s1",
                "automated",
                "<command-message>clear</command-message>",
            ),
        ],
        "",
    );
    assert_text(
        recall(dir.path()).args(["classify", "--all"]),
        0,
        "classified 2 session(s): 1 automated, 1 interactive\n",
        "",
    );
}

fn index_claude_sessions(dir: &Path, sessions: &[(&str, &str)]) {
    write_sessions(dir, sessions);
    index_stderr(dir);
}

#[track_caller]
fn assert_keyword_search(cmd: &mut Command, hits: (Value, String), note: Option<&str>) {
    assert_read(cmd, hits, &[Some(MODEL_NOT_INSTALLED_NOTE), note], "", None);
}

const AUTOMATED_OPENER: &str = r#"{"type":"user","cwd":"/other","message":{"role":"user","content":"<command-message>clear</command-message>"},"timestamp":"2026-03-01T00:00:00Z"}"#;
const AUTOMATED_AUTH_TURN: &str = r#"{"type":"user","cwd":"/other","message":{"role":"user","content":"authentication flow review"},"timestamp":"2026-03-01T00:01:00Z"}"#;
#[test]
fn search_reports_automated_matches_in_the_cli_envelope() {
    let human = question("authentication notes");
    let dir = indexed(&[
        (
            "auto",
            &format!("{AUTOMATED_OPENER}\n{AUTOMATED_AUTH_TURN}"),
        ),
        ("human", &human),
        ("human2", &human),
    ]);
    let humans = &[("human", 3), ("human2", 4)][..];
    let excerpt = "authentication notes";
    for (query, filter, rows, excluded) in [
        ("authentication", &[][..], humans, true),
        ("authentication", &["--project", "/proj"], humans, false),
        ("authentication", &["--limit", "1"], &humans[..1], true),
        ("notes", &[], humans, false),
        ("review", &[], &[], true),
    ] {
        assert_keyword_search(
            recall(dir.path()).args(["search", query]).args(filter),
            search_matches(rows, excerpt),
            excluded.then_some(AUTOMATED_EXCLUDED_NOTE),
        );
    }
    fixture_sql(
        dir.path(),
        "INSERT INTO session_files(session_id,path) VALUES ('auto','/proj/auto.rs')",
    );
    assert_read(
        recall(dir.path()).args(["search", "--file", "auto.rs"]),
        search_matches(&[], ""),
        &[Some(AUTOMATED_EXCLUDED_NOTE)],
        "",
        None,
    );
}

fn assert_read_only_modes(path: &Path, check: impl Fn(bool)) {
    for name in ["recall.db-wal", "recall.db-shm"] {
        let _ = fs::remove_file(path.join(name));
    }
    let (_, status) = status_report([1, 1, 0], false);
    with_read_only(path, || {
        check(false);
        assert_text(
            recall(path)
                .current_dir(path)
                .env("RECALL_DB", "recall.db")
                .arg("status"),
            0,
            &status,
            "",
        );
        assert_preview(
            recall(path).args(["classify", "--all"]),
            &[("s1", "interactive", "hello world recall")],
            "",
        );
    });
    assert_eq!(listing(path), ["claude", "recall.db"]);
    fs::write(path.join("recall.db-wal"), []).unwrap();
    with_read_only(path, || {
        assert_text(recall(path).arg("status"), 0, &status, "")
    });
    with_stale_snapshot(path, || {
        check(true);
        for (args, message) in [
            (
                &["classify", "--all", "--dry-run"][..],
                READ_ONLY_DIR_NOTE.to_owned(),
            ),
            (
                &["show", "s2"],
                format!("No session found matching 's2'; {READ_ONLY_DIR_NOTE}"),
            ),
        ] {
            assert_text(
                recall(path).args(args).arg("--json"),
                65,
                "",
                &format!(
                    "{{\"error\":{{\"code\":\"DATA_ERROR\",\"message\":\"{message}\",\"retryable\":false}}}}\n"
                ),
            );
        }
    });
}

#[test]
fn status_of_an_unreadable_database_in_a_read_only_directory_names_the_path_it_was_given() {
    use std::os::unix::fs::PermissionsExt;

    let root = TempDir::new().unwrap();
    let dir_whose_uri_escapes_a_space_and_a_hash = root.path().join("a b#c");
    fs::create_dir(&dir_whose_uri_escapes_a_space_and_a_hash).unwrap();
    let db = dir_whose_uri_escapes_a_space_and_a_hash.join("recall.db");
    fs::write(&db, b"").unwrap();
    fs::set_permissions(&db, fs::Permissions::from_mode(0o000)).unwrap();
    with_read_only(&dir_whose_uri_escapes_a_space_and_a_hash, || {
        assert_text(
            recall(root.path()).env("RECALL_DB", &db).arg("status"),
            74,
            "",
            &format!(
                "error: unable to open database file: {}: Error code 14: unable to open database file\n",
                db.display()
            ),
        );
    });
}

fn leave_uncheckpointed_wal(dir: &Path) {
    let _ = fs::remove_file(dir.join("recall.db-shm"));
    fs::write(dir.join("recall.db-wal"), b"uncheckpointed-frames").unwrap();
}

fn with_read_only(dir: &Path, check: impl FnOnce()) {
    let _restore = permissions::temporary_mode(dir, 0o555);
    check();
}

fn index_snapshot(dir: &Path) -> (Vec<String>, Vec<u8>) {
    (listing(dir), fs::read(dir.join("recall.db")).unwrap())
}

fn with_stale_snapshot(dir: &Path, check: impl FnOnce()) {
    leave_uncheckpointed_wal(dir);
    let before = index_snapshot(dir);
    with_read_only(dir, check);
    assert!(index_snapshot(dir) == before, "a read changed the index");
    assert_eq!(
        fs::read(dir.join("recall.db-wal")).unwrap(),
        b"uncheckpointed-frames"
    );
}

const UNSUPPORTED_INDEX: &str = "this index's schema predates recall 0.14.0 and cannot be opened; build a new index with `recall index` at another `--db-path`, or upgrade this one by running `recall classify` from recall 0.16.1 on it";

const VECTOR_RANGES_INDEX: &str = "this index stores its embeddings in an earlier layout; unset `RECALL_DB` and drop `--db-path` to build a new index with `recall index`, or use this index with the recall version that built it";

#[test]
fn schema_refusals_preserve_the_index_and_report_the_checkpoint_read_by_each_command() {
    const INCOMPLETE: &str = "this index was not fully created; run `recall index` to finish it";
    for (reason, schema) in [
        (INCOMPLETE, "DROP TABLE parse_diagnostics"),
        (
            UNSUPPORTED_INDEX,
            "CREATE TABLE sessions (session_id TEXT PRIMARY KEY)",
        ),
        (
            VECTOR_RANGES_INDEX,
            "ALTER TABLE qa_chunks ADD COLUMN vec_rowid_lo INTEGER",
        ),
        (
            VECTOR_RANGES_INDEX,
            "DROP INDEX idx_qa_chunks_pending; ALTER TABLE qa_chunks DROP COLUMN embedded",
        ),
        (
            UNSUPPORTED_INDEX,
            "CREATE TABLE sessions (
                 session_id TEXT PRIMARY KEY, source TEXT, file_path TEXT, project TEXT,
                 slug TEXT, timestamp INTEGER, mtime REAL, session_type TEXT,
                 files_scanned INTEGER
             );
             CREATE VIRTUAL TABLE messages USING fts5(
                 session_id UNINDEXED, role, text, tokenize='trigram'
             );
             INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp)
                 VALUES ('s1', 'claude', '/gone/s1.jsonl', '/p', 'slug', 0);
             INSERT INTO messages (session_id, role, text) VALUES ('s1', 'user', 'hello world');",
        ),
    ] {
        let dir = TempDir::new().unwrap();
        let path = dir.path();
        if reason != UNSUPPORTED_INDEX {
            index_claude_sessions(path, S1);
        }
        fixture_sql(path, schema);
        let check_reads = |suffix: &str| {
            let before = index_snapshot(path);
            for args in [&["search", "hello"][..], &["status"], &["show", "s1"]] {
                assert_text(
                    recall(path).args(args),
                    65,
                    "",
                    &format!("error: {reason}{suffix}\n"),
                );
                let after = index_snapshot(path);
                assert!(after.1 == before.1, "{args:?} changed the database");
                if reason == UNSUPPORTED_INDEX || !suffix.is_empty() {
                    assert_eq!(after.0, before.0);
                }
            }
        };
        check_reads("");
        if reason != INCOMPLETE {
            let before = index_snapshot(path);
            let refusal = format!("error: {reason}\n");
            let (detail, remedy) = reason.split_once("; ").unwrap();
            let (stdout, _) = output_at(recall(path).arg("doctor"), 0);
            assert!(
                stdout.contains(&format!("  schema [FAIL] {detail} -> {remedy}\n")),
                "{stdout}"
            );
            assert!(index_snapshot(path) == before, "doctor changed the index");

            for args in [
                &["classify", "--dry-run"][..],
                &["classify"],
                &["index"],
                &["rebuild"],
            ] {
                let (stdout, stderr) = output_at(recall(path).args(args), 65);
                assert!(stdout.is_empty(), "{args:?}: {stdout}");
                if args[0] == "classify" {
                    assert_eq!(stderr, refusal, "{args:?}");
                } else {
                    assert!(stderr.ends_with(&refusal), "{stderr}");
                }
                assert!(index_snapshot(path) == before, "{args:?} changed the index");
            }
        }
        fixture_sql(path, "PRAGMA journal_mode=WAL");
        with_stale_snapshot(path, || check_reads(&format!("; {READ_ONLY_DIR_NOTE}")));
    }
}

#[track_caller]
fn assert_empty_search(cmd: &mut Command, stale: Option<&str>, warning: &str) {
    assert_read(
        cmd,
        (json!({"results":[]}), ""),
        &[stale],
        &format!("{warning}{NO_SESSIONS_INDEXED}"),
        None,
    );
}

#[test]
fn empty_search_keeps_its_results_and_reports_stale_snapshots() {
    for indexed in [false, true] {
        let dir = TempDir::new().unwrap();
        let path = dir.path();
        if indexed {
            index_stderr(path);
        } else {
            fixture_sql(path, "PRAGMA journal_mode = WAL;");
        }
        let check =
            |stale| assert_empty_search(recall(path).args(["search", "anything"]), stale, "");
        check(None);
        with_stale_snapshot(path, || check(Some(READ_ONLY_DIR_NOTE)));
    }
}

const FOREIGN_IDENTITY_NOTE: &str = "semantic search unavailable: index embedding identity mismatch; use a separate --db-path for this model or select the matching --model-manifest; results are text-only";

#[test]
fn index_reports_parse_loss_on_json_and_human_surfaces_until_source_repair() {
    let dir = TempDir::new().unwrap();
    let claude = dir.path().join("claude");
    let codex = dir.path().join("codex");
    fs::create_dir(&claude).unwrap();
    fs::create_dir(&codex).unwrap();
    let path = claude.join("partial.jsonl");
    let good = b"{\"type\":\"user\",\"message\":{\"content\":\"secret-conversation-body\"}}\n";
    let damaged = b"{broken-secret-body\n\xff\n{\"type\":\"progress\"}\n{\"message\":";
    fs::write(&path, [good.as_slice(), damaged].concat()).unwrap();
    fs::write(codex.join("ignored.jsonl"), "{\"type\":\"event_msg\"}\n").unwrap();
    let notes = [
        counts::invalid_lines_note(path.display(), 1, 1),
        counts::incomplete_tail_note(path.display()),
    ];
    let diagnostics = [counts::claude_diagnostic(&path, [1; 3], false)];
    let parsed_counts = [ONE_SESSION_PARSED_AND_CHUNKED, &[("files_empty", 1)]].concat();
    let unchanged = [
        ("chunks_pending_snapshot", 1),
        ("files_empty", 1),
        ("files_unchanged", 1),
        ("sessions_stored", 1),
    ];

    let first_text = successful_stderr(
        recall(&dir.path().join("text-run"))
            .env("RECALL_CLAUDE_DIR", &claude)
            .arg("index"),
    );
    assert_warnings(&first_text, &notes);
    assert!(!first_text.contains("secret-"));
    assert_in_order(&first_text, "\nindex: chunking: committed", &notes[0]);
    assert_in_order(&first_text, &notes[1], "\nCreated 1 chunks\n");

    for (command, counts) in [
        ("index", parsed_counts.as_slice()),
        ("index", unchanged.as_slice()),
        ("rebuild", parsed_counts.as_slice()),
    ] {
        let stderr = check_index_report(dir.path(), command, counts, &diagnostics, &notes);
        assert!(!stderr.contains("secret-"), "{stderr}");
    }
    let stderr = index_stderr(dir.path());
    assert!(
        stderr.contains("\n1 sessions stored; 1 file(s) with unresolved parsing diagnostics\n"),
        "{stderr}"
    );
    assert_warnings(&stderr, &notes);
    assert!(!stderr.contains("secret-"), "{stderr}");

    fs::write(
        &path,
        [
            good.as_slice(),
            b"{\"type\":\"assistant\",\"message\":{\"content\":\"repaired-answer\"}}\n",
        ]
        .concat(),
    )
    .unwrap();
    let repaired = check_index_report(
        dir.path(),
        "index",
        &[
            ("chunks_pending_snapshot", 1),
            ("chunks_reconciled_created_committed", 1),
            ("chunks_removed_committed", 1),
            ("files_empty", 1),
            ("files_updated", 1),
            ("sessions_stored", 1),
        ],
        &[],
        &[],
    );
    assert!(
        !repaired.contains("warning: ") && !repaired.contains("secret-"),
        "{repaired}"
    );
    assert_clean_json(
        recall(dir.path()).args(["show", "partial"]),
        &json!({
            "messages": [
                {"role": "user", "text": "secret-conversation-body"},
                {"role": "assistant", "text": "repaired-answer"},
            ],
            "project": "",
            "session_id": "partial",
            "slug": "partial",
            "source": "claude",
            "timestamp": null,
        }),
    );
}

#[test]
fn index_reports_real_file_read_failure_then_recovers() {
    let dir = TempDir::new().unwrap();
    let claude = write_sessions(dir.path(), S1);
    let path = claude.join("s1.jsonl");
    let restore = permissions::temporary_mode(&path, 0);
    check_index_report(
        dir.path(),
        "index",
        &[("files_failed", 1)],
        &[counts::claude_diagnostic(&path, [0; 3], true)],
        &[counts::read_error_note(path.display())],
    );
    drop(restore);
    check_index_report(
        dir.path(),
        "index",
        ONE_SESSION_PARSED_AND_CHUNKED,
        &[],
        &[],
    );

    let _restore = permissions::temporary_mode(&path, 0);
    successful_stderr(recall(dir.path()).arg("rebuild"));
    assert_text(recall(dir.path()).args(["show", "s1"]), 0, SHOW_S1, "");
}

const S1: &[(&str, &str)] = &[("s1", SESSION_LINE)];
const SESSION_LINE: &str = r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"hello world recall"},"timestamp":"2026-03-01T00:00:00Z"}"#;

fn index_stderr(dir: &Path) -> String {
    successful_stderr(recall(dir).arg("index"))
}

fn assert_in_order(stderr: &str, first: &str, second: &str) {
    let position = |text: &str| {
        stderr
            .find(text)
            .unwrap_or_else(|| panic!("stderr should contain {text:?}, got: {stderr}"))
    };
    assert!(position(first) < position(second), "got: {stderr}");
}

#[test]
fn index_logs_session_counts_for_chunk_creation() {
    let dir = TempDir::new().unwrap();
    let claude = write_sessions(dir.path(), S1);
    fs::copy(claude.join("s1.jsonl"), claude.join("s2.jsonl")).unwrap();
    let stderr = successful_stderr(
        recall(dir.path())
            .arg("index")
            .env("RUST_LOG", "recall::indexer=debug")
            .env("NO_COLOR", "1"),
    );
    let events: Vec<_> = stderr
        .lines()
        .filter_map(|line| {
            line.find("DEBUG recall::indexer")
                .map(|start| &line[start..])
        })
        .filter(|event| event.contains("Chunking complete"))
        .collect();
    assert_eq!(
        events,
        [
            "DEBUG recall::indexer::chunks: Chunking complete sessions=2 batches=1 scans=1 messages=2"
        ]
    );
}

const INCOMPLETE_CLAUDE_PRESERVED: &str = "claude root could not be fully read — preserved 1 existing session(s), none deleted this run; check that the root is an absolute path and check the directory's permissions and access, then re-run `recall index` so the next full scan can reconcile any genuinely deleted sessions";

#[test]
fn skipped_roots_report_the_same_reason_and_remedy_in_json_and_on_stderr() {
    let dir = TempDir::new().unwrap();
    write_sessions(dir.path(), S1);
    let absent = dir.path().join("absent");
    let incomplete = Path::new("");
    let cases = [
        (
            incomplete,
            0,
            "incomplete_enumeration",
            "claude root could not be fully read; some sessions may be missing from the index. check that the root is an absolute path and check the directory's permissions and access, then re-run `recall index`",
        ),
        (
            absent.as_path(),
            1,
            "missing_root",
            "claude root unavailable — preserved 1 existing session(s), none deleted this run; re-run `recall index` once the root is back so a full scan can reconcile any genuinely deleted sessions",
        ),
        (
            incomplete,
            1,
            "incomplete_enumeration",
            INCOMPLETE_CLAUDE_PRESERVED,
        ),
    ];
    for (root, preserved, reason, note) in cases {
        if root == absent {
            index_stderr(dir.path());
        }
        let index = || {
            let mut cmd = recall(dir.path());
            cmd.env("RECALL_CLAUDE_DIR", root).arg("index");
            cmd
        };
        let (json, _) = json_output(&mut index());
        assert_eq!(
            json["data"]["skipped_roots"],
            json!([{"source":"claude","preserved_sessions":preserved,"reason":reason}])
        );
        assert_eq!(json["notes"], json!([counts::MISSING_MODEL_NOTE, note]));
        let stderr = successful_stderr(&mut index());
        assert_warnings(&stderr, &[note.to_owned()]);
    }
}

#[test]
fn empty_claude_config_dir_keeps_indexed_sessions_when_cwd_has_a_projects_dir() {
    let dir = TempDir::new().unwrap();
    let home = dir.path().join("home");
    let config_dir = dir.path().join("config");
    let work_dir = dir.path().join("work");
    fs::create_dir_all(home.join(".claude").join("projects")).unwrap();
    let session_dir = config_dir.join("projects").join("p");
    fs::create_dir_all(&session_dir).unwrap();
    fs::write(session_dir.join("s1.jsonl"), SESSION_LINE).unwrap();
    fs::create_dir_all(work_dir.join("projects")).unwrap();
    for config in [config_dir.as_path(), Path::new("")] {
        let mut cmd = recall(dir.path());
        cmd.env_remove("RECALL_CLAUDE_DIR").env("HOME", &home);
        let stderr = successful_stderr(
            cmd.env("CLAUDE_CONFIG_DIR", config)
                .current_dir(&work_dir)
                .arg("index"),
        );
        assert_keyword_search(
            recall(dir.path())
                .env_remove("RECALL_CLAUDE_DIR")
                .env("HOME", &home)
                .args(["search", "hello"]),
            search_matches(&[("s1", 1)], "hello world recall"),
            None,
        );
        if config.as_os_str().is_empty() {
            assert!(
                stderr.contains(&format!("\nwarning: {INCOMPLETE_CLAUDE_PRESERVED}\n")),
                "{stderr}"
            );
        }
    }
}

#[test]
fn classify_keeps_known_labels_and_previews_the_stored_first_turn_when_the_log_is_missing() {
    const WARNING: &str = "warning: provenance unavailable (missing file): 1 session(s); existing labels retained, unclassified rows use first-turn fallback\n";
    let id = "h\x07u\nman";
    let repeated = "あ".repeat(75);
    let text = format!("  \t質問\n{repeated}\x1b[1mbcd\x1b[0m");
    let dir = indexed(&[(id, &question(&text))]);
    fs::remove_file(dir.path().join("claude").join(format!("{id}.jsonl"))).unwrap();
    assert_text(
        recall(dir.path()).args(["classify", "--all"]),
        0,
        "classified 0 session(s): 0 automated, 0 interactive\n",
        WARNING,
    );
    fixture_sql(dir.path(), "UPDATE sessions SET session_type = NULL");
    assert_preview(
        recall(dir.path()).arg("classify"),
        &[("hu\nman", "interactive", &format!("質問 {repeated}bc"))],
        WARNING,
    );
}

#[test]
fn recall_search_with_a_not_query_returns_only_the_sessions_without_the_excluded_word() {
    let dir = indexed(&[
        ("wanted", &question("authentication notes")),
        ("excluded", &question("authentication and deployment notes")),
        ("unrelated", &question("checklist for release")),
    ]);
    assert_read(
        recall(dir.path()).args(["search", "authentication NOT deployment"]),
        search_matches(&[("wanted", 3)], "authentication notes"),
        &[],
        "",
        None,
    );
}

#[test]
fn search_limits_print_the_corresponding_prefix_of_the_default_order() {
    let dir = TempDir::new().unwrap();
    let question = "authentication notes";
    let older = user_line(question, "1970-01-01T00:00:00Z");
    let newest = user_line(question, "2999-01-01T00:00:00Z");
    let older_sessions = ["a1", "a2", "a3", "a4", "a5"].map(|id| (id, older.as_str()));
    write_sessions(dir.path(), &older_sessions);
    index_claude_sessions(dir.path(), &[("z-newest", &newest)]);

    let ranked = [
        ("z-newest", 6, "2999-01-01", 32_472_144_000_000),
        ("a1", 1, "1970-01-01", 0),
        ("a2", 2, "1970-01-01", 0),
        ("a3", 3, "1970-01-01", 0),
        ("a4", 4, "1970-01-01", 0),
        ("a5", 5, "1970-01-01", 0),
    ];
    for limit in (1..=ranked.len()).map(Some).chain([None]) {
        let mut cmd = recall(dir.path());
        cmd.args(["search", "authentication"]);
        if let Some(n) = limit {
            cmd.arg("--limit").arg(n.to_string());
        }
        let rows = &ranked[..limit.unwrap_or(ranked.len())];
        assert_keyword_search(
            &mut cmd,
            dated_search_matches(rows.iter().copied(), question),
            None,
        );
    }
}

#[test]
fn search_reports_incomplete_results_only_when_the_unknown_source_can_rank() {
    for (valid, weird, incomplete) in [
        (
            "authentication",
            "authentication retry logic for the session refresh path in the gateway service",
            false,
        ),
        ("authentication notes", "authentication notes", true),
    ] {
        let dir = indexed(&[("valid", &question(valid)), ("weird", &question(weird))]);
        assert_eq!(
            fixture_db(dir.path())
                .execute(
                    "UPDATE sessions SET source = 'gemini' WHERE session_id = 'weird'",
                    []
                )
                .unwrap(),
            1
        );
        assert_read(
            recall(dir.path()).args(["search", "authentication", "--limit", "1"]),
            search_matches(&[("valid", 1)], valid),
            &[
                Some(MODEL_NOT_INSTALLED_NOTE),
                incomplete.then_some(INCOMPLETE_RESULTS_NOTE),
            ],
            "",
            Some("matching sessions skipped"),
        );
    }
}
