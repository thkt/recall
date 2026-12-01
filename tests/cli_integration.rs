use std::fs;
#[cfg(unix)]
use std::mem::DropGuard;
use std::path::{Path, PathBuf};
use std::process::Command;

use tempfile::TempDir;

#[cfg(unix)]
#[path = "support/root_skip.rs"]
mod root_skip;

#[path = "support/stale_snapshot_note.rs"]
mod stale_snapshot_note;
use stale_snapshot_note::READ_ONLY_DIR_NOTE;

#[path = "support/index_counts.rs"]
mod counts;
use counts::{ONE_SESSION_PARSED_AND_CHUNKED, index_counts};

fn recall(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_recall"));
    cmd.env("RECALL_DB", dir.join("recall.db"))
        .env("RECALL_MODEL_DIR", dir.join("no-model"))
        .env_remove("RECALL_MODEL_MANIFEST")
        .env("RECALL_CLAUDE_DIR", dir.join("no-claude"))
        .env("RECALL_CODEX_DIR", dir.join("no-codex"))
        .env_remove("RECALL_CODEX_ARCHIVED_DIR")
        .env_remove("CLAUDE_CONFIG_DIR")
        .env_remove("RECALL_TOKEN_BUDGET")
        .env_remove("RECALL_FORWARD_PAUSE_MS")
        .env("XDG_DATA_HOME", dir.join("data"))
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .env("HF_HOME", dir.join("hf"))
        .env_remove("__RECALL_GEMMA_PROBE")
        .env_remove("__RECALL_GEMMA_SPEC")
        .env_remove("CLAUDE_CODE_SESSION_ID")
        // why-not: CLICOLOR_FORCE, because clap then colours its errors and help even into a pipe
        .env_remove("CLICOLOR_FORCE")
        .env_remove("RUST_LOG");
    cmd
}

fn exit_code(cmd: &mut Command) -> i32 {
    cmd.output()
        .expect("spawn recall binary")
        .status
        .code()
        .expect("process returned an exit code")
}

fn outcome(cmd: &mut Command) -> (Option<i32>, String, String) {
    let out = cmd.output().expect("spawn recall binary");
    (
        out.status.code(),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

fn listing(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

fn help_text(db: &Path) -> String {
    format!(
        concat!(
            "Search past Claude Code and Codex sessions\n",
            "\n",
            "Usage: recall [OPTIONS] [COMMAND]\n",
            "\n",
            "Commands:\n",
            "  index     Parse, chunk, and embed new session logs (incremental)\n",
            "  rebuild   Re-parse and re-embed every present session; a missing or unreadable source root keeps its existing index\n",
            "  model     Manage the embedding model\n",
            "  search    Search indexed sessions (default when query is provided)\n",
            "  show      Show full conversation of a session\n",
            "  classify  Classify existing sessions from source provenance and their first user turn\n",
            "  status    Show index and embedding status\n",
            "  doctor    Diagnose a broken index: corruption, orphaned rows, the model identity, and a live model load probe. Read-only by default; `--fix` repairs orphan embeddings, recovers the model, and re-runs the checks. Other remedies point at index/rebuild/model download, --model-manifest, or a separate --db-path\n",
            "  help      Print this message or the help of the given subcommand(s)\n",
            "\n",
            "Options:\n",
            "  -v, --verbose\n",
            "          Show diagnostic output\n",
            "      --db-path <DB_PATH>\n",
            "          Database file path (default: <data dir>/recall/indexes/<model-identity>/recall.db, where <data dir> is an absolute XDG_DATA_HOME or ~/.local/share; `recall status --verbose` prints the path in use; env: RECALL_DB) [env: RECALL_DB={}]\n",
            "      --model-manifest <MODEL_MANIFEST>\n",
            "          Pinned Gemma model manifest. Select an older saved manifest to roll back [env: RECALL_MODEL_MANIFEST=]\n",
            "      --json\n",
            "          Emit a machine-readable JSON envelope instead of human-readable text\n",
            "  -h, --help\n",
            "          Print help\n",
        ),
        db.display()
    )
}

fn json_outcome(cmd: &mut Command) -> (Option<i32>, serde_json::Value, String) {
    let (code, stdout, stderr) = outcome(cmd);
    let envelope = stdout
        .strip_suffix('\n')
        .filter(|line| !line.contains('\n'))
        .and_then(|line| serde_json::from_str(line).ok())
        .unwrap_or_else(|| {
            panic!("stdout should be one JSON line; exit {code:?}, stdout {stdout:?}, stderr {stderr:?}")
        });
    (code, envelope, stderr)
}

#[track_caller]
fn assert_json(cmd: &mut Command, expected: &serde_json::Value, stderr: &str) {
    let (code, data, errors) = json_outcome(cmd);
    assert_eq!(code, Some(0), "{cmd:?}: {errors}");
    assert_eq!(&data, expected, "{cmd:?}");
    assert_eq!(errors, stderr, "{cmd:?}");
}

#[track_caller]
fn assert_text(cmd: &mut Command, code: i32, stdout: &str, stderr: &str) {
    let (status, output, errors) = outcome(cmd);
    assert_eq!(status, Some(code), "{cmd:?}: {errors}");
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
fn unknown_flag_exits_usage() {
    let dir = TempDir::new().unwrap();

    assert_text(
        recall(dir.path()).arg("--no-such-flag"),
        64,
        "",
        concat!(
            "error: unexpected argument '--no-such-flag' found\n",
            "\n",
            "Usage: recall [OPTIONS] [COMMAND]\n",
            "\n",
            "For more information, try '--help'.\n",
        ),
    );
}

#[test]
fn help_exits_success() {
    let dir = TempDir::new().unwrap();

    assert_text(
        recall(dir.path()).arg("--help"),
        0,
        &help_text(&dir.path().join("recall.db")),
        "",
    );
}

#[test]
fn show_search_and_classify_preview_report_a_missing_database_without_creating_it() {
    let dir = TempDir::new().unwrap();
    for (file, all) in [("recall.db", false), ("absent/nested/recall.db", true)] {
        let db = dir.path().join(file);
        for (args, code, message) in [
            (
                &["show", "deadbeef"][..],
                64,
                "error: Database not found. Run `recall index` first.\n",
            ),
            (&["search", "anything"], 0, NO_SESSIONS_INDEXED),
            (&["someword"], 0, NO_SESSIONS_INDEXED),
        ] {
            assert_text(
                recall(dir.path()).env("RECALL_DB", &db).args(args),
                code,
                "",
                message,
            );
            assert!(listing(dir.path()).is_empty());
        }
        assert_json(
            recall(dir.path())
                .env("RECALL_DB", &db)
                .args(["search", "anything", "--json"]),
            &serde_json::json!({"data":{"results":[]},"degraded":false,"notes":[]}),
            NO_SESSIONS_INDEXED,
        );
        let mut preview = recall(dir.path());
        preview
            .arg("--db-path")
            .arg(&db)
            .args(["classify", "--dry-run", "--json"]);
        if all {
            preview.arg("--all");
        }
        assert_json(
            &mut preview,
            &serde_json::json!({
                "data":{"automated":0,"classified":0,"dry_run":true,"interactive":0},
                "degraded":false,"notes":[]
            }),
            "",
        );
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
        assert_eq!(exit_code(command().env("RECALL_DB", &db).arg("index")), 0);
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
        let expected = format!(
            "Sessions: 0\nQA chunks: 0\nEmbedded: 0/0\nModel: not installed (run `recall model download`)\nDB: {}\n",
            db.display()
        );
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

#[test]
fn indexing_over_an_old_embedding_table_with_rows_refuses_and_keeps_them() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("recall.db");
    rusqlite::Connection::open(&db)
        .unwrap()
        .execute_batch(
            "CREATE TABLE vec_chunks (chunk_id INTEGER, embedding BLOB);
             INSERT INTO vec_chunks VALUES (7, x'00');",
        )
        .unwrap();

    let (code, stdout, stderr) = outcome(recall(dir.path()).arg("index"));

    assert_eq!((code, stdout.as_str()), (Some(65), ""));
    assert!(
        stderr.ends_with(&format!("error: {UNSUPPORTED_INDEX}\n")),
        "{stderr}"
    );
    assert_eq!(
        rusqlite::Connection::open(&db)
            .unwrap()
            .query_row("SELECT chunk_id FROM vec_chunks", [], |r| r
                .get::<_, i64>(0))
            .unwrap(),
        7
    );
}

fn seed_indexed_session(dir: &Path) {
    let claude_dir = write_session(dir, SESSION_LINE);
    assert_eq!(
        exit_code(
            recall(dir)
                .env("RECALL_CLAUDE_DIR", &claude_dir)
                .arg("index")
        ),
        0,
        "index should build the DB and exit 0"
    );
}

fn hello_matches(sessions: &[u8]) -> String {
    use std::fmt::Write;

    let mut text = format!("Found {} sessions:\n\n", sessions.len());
    for (position, id) in sessions.iter().enumerate() {
        write!(text,
            "[{}] 2026-03-01 | s{id} | proj [claude]\n    /proj\n    ID: s{id}\n    > hello world recall\n    inspect: recall show s{id} --chunk {id} --window 3\n\n",
            position + 1
        ).unwrap();
    }
    text
}

fn s1_match() -> serde_json::Value {
    serde_json::json!({
        "chunk": 1,
        "excerpt": "hello world recall",
        "inspect": "recall show s1 --chunk 1 --window 3",
        "project": "/proj",
        "session_id": "s1",
        "slug": "s1",
        "source": "claude",
        "timestamp": 1_772_323_200_000_i64,
    })
}

const SHOW_S1: &str = concat!(
    "# s1\n",
    "- session_id: s1\n",
    "- date: 2026-03-01\n",
    "- project: /proj\n",
    "- source: claude\n",
    "\n",
    "## [user]\n",
    "hello world recall\n",
    "\n",
);

fn show_s1() -> serde_json::Value {
    serde_json::json!({
        "messages": [{"role": "user", "text": "hello world recall"}],
        "project": "/proj",
        "session_id": "s1",
        "slug": "s1",
        "source": "claude",
        "timestamp": 1_772_323_200_000_i64,
    })
}

fn status_of_one_session() -> serde_json::Value {
    serde_json::json!({"embedded": 0, "model_ready": false, "qa_chunks": 1, "sessions": 1})
}

fn doctor_of_a_sound_index_without_the_model() -> serde_json::Value {
    serde_json::json!({
        "checks": [
            {"detail": null, "name": "integrity", "ok": true, "remedy": null},
            {"detail": null, "name": "orphan_embeddings", "ok": true, "remedy": null},
            {"detail": null, "name": "orphan_chunks", "ok": true, "remedy": null},
            {"detail": null, "name": "model_identity", "ok": true, "remedy": null},
            {
                "detail": "model not installed; search runs FTS-only",
                "name": "model",
                "ok": true,
                "remedy": null,
            },
        ],
        "healthy": true,
        "model_recovered": null,
        "model_recovery_retryable": null,
        "repaired": null,
    })
}

macro_rules! model_not_installed {
    () => {
        "note: embedding model not installed; run `recall model download` to enable semantic search."
    };
}
const MODEL_NOT_INSTALLED_STDERR: &str = concat!(model_not_installed!(), "\n");
const MODEL_NOT_INSTALLED_INDEX_NOTE: &str = model_not_installed!();

#[track_caller]
fn assert_index_json_without_the_model(
    cmd: &mut Command,
    counts: &[(&str, u64)],
    diagnostics: &[serde_json::Value],
    notes: &[String],
) -> String {
    let (code, mut envelope, stderr) = json_outcome(cmd.arg("--json"));
    assert_eq!(code, Some(0), "{cmd:?}: {stderr}");
    let seconds = envelope["data"]["observations"]
        .as_object_mut()
        .unwrap()
        .remove("seconds")
        .unwrap();
    assert!(seconds["total"].is_number(), "{seconds}");
    let notes = [&[MODEL_NOT_INSTALLED_INDEX_NOTE.to_owned()], notes].concat();
    assert_eq!(
        envelope,
        serde_json::json!({
            "data": {
                "embedded": 0, "failed_count": 0, "observations": {"counts": index_counts(counts)},
                "parse_diagnostics": diagnostics, "preserved_embedded": 0, "skipped_roots": [],
            },
            "degraded": true, "notes": notes,
        }),
        "{cmd:?}"
    );
    stderr
}

const MODEL_NOT_INSTALLED_NOTE: &str = "semantic search unavailable: embedding model not installed; run `recall model download` to enable semantic search";
const STATUS_OF_ONE_SESSION: &str = "Sessions: 1\nQA chunks: 1\nEmbedded: 0/1\nModel: not installed (run `recall model download`)\n";

#[test]
fn read_commands_keep_their_data_and_report_only_stale_snapshots() {
    let dir = TempDir::new().unwrap();
    seed_indexed_session(dir.path());
    let check = |stale: bool| {
        for (args, data, text, model_note, stderr) in [
            (&["show", "s1"][..], show_s1(), SHOW_S1, None, ""),
            (
                &["search", "hello"],
                serde_json::json!({"results": [s1_match()]}),
                &hello_matches(&[1]),
                Some(MODEL_NOT_INSTALLED_NOTE),
                MODEL_NOT_INSTALLED_STDERR,
            ),
            (
                &["status"],
                status_of_one_session(),
                STATUS_OF_ONE_SESSION,
                None,
                "",
            ),
            (
                &["doctor"],
                doctor_of_a_sound_index_without_the_model(),
                concat!(
                    "Health: healthy\n  integrity [ok]\n  orphan_embeddings [ok]\n  orphan_chunks [ok]\n",
                    "  model_identity [ok]\n  model [ok] model not installed; search runs FTS-only\n"
                ),
                None,
                MODEL_NOT_INSTALLED_STDERR,
            ),
        ] {
            let notes: Vec<_> = model_note
                .into_iter()
                .chain(stale.then_some(READ_ONLY_DIR_NOTE))
                .collect();
            assert_json(
                recall(dir.path()).args(args).arg("--json"),
                &serde_json::json!({"data":data, "degraded":!notes.is_empty(), "notes":notes}),
                stderr,
            );
            let text_stderr = if stale {
                format!("{stderr}note: {READ_ONLY_DIR_NOTE}\n")
            } else {
                stderr.to_owned()
            };
            assert_text(recall(dir.path()).args(args), 0, text, &text_stderr);
        }
    };
    check(false);
    leave_uncheckpointed_wal(dir.path());
    assert_json(
        recall(dir.path()).args(["show", "s1", "--json"]),
        &serde_json::json!({"data":show_s1(), "degraded":false, "notes":[]}),
        "",
    );
    #[cfg(unix)]
    with_stale_snapshot(dir.path(), || check(true));
}

#[test]
fn the_inspect_command_from_search_opens_the_matching_message_window() {
    let dir = TempDir::new().unwrap();
    seed_indexed_session(dir.path());
    let (_, search, _) = json_outcome(recall(dir.path()).args(["search", "hello", "--json"]));
    let hint = search["data"]["results"][0]["inspect"].as_str().unwrap();
    let args = hint.strip_prefix("recall ").unwrap().split_whitespace();
    let mut expected = show_s1();
    expected["chunk"] = 1.into();
    expected["window"] = 3.into();
    expected["messages"][0]["rowid"] = 1.into();
    expected["messages"][0]["in_chunk"] = true.into();
    assert_json(
        recall(dir.path()).args(args).arg("--json"),
        &serde_json::json!({"data":expected,"degraded":false,"notes":[]}),
        "",
    );
}

#[cfg(unix)]
#[test]
fn a_closed_output_pipe_exits_zero_and_an_unwritable_stdout_exits_74() {
    use std::io::pipe;
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixDatagram;

    let dir = TempDir::new().unwrap();
    let (reader, writer) = pipe().unwrap();
    drop(reader);
    let closed = recall(dir.path())
        .args(["model", "manifest", "--json"])
        .stdout(writer)
        .output()
        .unwrap();
    assert_eq!(closed.status.code(), Some(0));
    assert!(closed.stderr.is_empty());

    let unconnected = UnixDatagram::unbound().unwrap();
    let failed = recall(dir.path())
        .args(["model", "manifest", "--json"])
        .stdout(OwnedFd::from(unconnected))
        .output()
        .unwrap();
    assert_eq!(failed.status.code(), Some(74));
    let report: serde_json::Value = serde_json::from_slice(&failed.stderr).unwrap();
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
        let json = format!(
            concat!(
                r#"{{"error":{{"code":"USAGE_ERROR","message":{message},"next_step":"See `recall --help`; if the index is missing, run `recall index` first.","retryable":false}}}}"#,
                "\n"
            ),
            message = serde_json::to_string(message).unwrap()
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
    index_claude_sessions(
        dir.path(),
        &[("ab-2", &[SESSION_LINE]), ("ab-1", &[SESSION_LINE])],
    );
    check(&["show", "absent"], "No session found matching 'absent'");
    check(
        &["show", "ab"],
        "Multiple sessions match 'ab':\n  ab-1  ab-1\n  ab-2  ab-2\nNarrow the session ID prefix to match exactly one session",
    );
}

#[test]
fn search_of_an_index_without_sessions_says_to_run_recall_index_in_text_and_json() {
    let dir = TempDir::new().unwrap();
    assert_eq!(exit_code(recall(dir.path()).arg("index")), 0);

    assert_text(
        recall(dir.path()).args(["search", "anything"]),
        0,
        "",
        NO_SESSIONS_INDEXED,
    );
    assert_json(
        recall(dir.path()).args(["search", "anything", "--json"]),
        &serde_json::json!({"data": {"results": []}, "degraded": false, "notes": []}),
        NO_SESSIONS_INDEXED,
    );
}

#[test]
fn index_json_without_sessions_reports_nothing_to_embed_the_missing_model_and_its_stage_lines() {
    let dir = TempDir::new().unwrap();

    let stderr =
        assert_index_json_without_the_model(recall(dir.path()).arg("index"), &[], &[], &[]);
    let mut lines = stderr.lines();
    assert_eq!(
        lines.next(),
        Some("index: total: started (not yet complete)")
    );
    assert_eq!(stderr.matches(MODEL_NOT_INSTALLED_STDERR).count(), 1);
    assert_eq!(lines.next_back(), Some(MODEL_NOT_INSTALLED_INDEX_NOTE));
    let summary = lines
        .next_back()
        .unwrap()
        .strip_prefix("index: observations: ")
        .unwrap();
    let observations: serde_json::Value = serde_json::from_str(summary).unwrap();
    assert_eq!(observations["counts"], index_counts(&[]));
}

#[test]
fn rebuild_json_reparses_an_unchanged_session_and_reports_it_unembedded() {
    let dir = TempDir::new().unwrap();
    seed_indexed_session(dir.path());

    assert_index_json_without_the_model(
        recall(dir.path())
            .env("RECALL_CLAUDE_DIR", dir.path().join("claude"))
            .arg("rebuild"),
        ONE_SESSION_PARSED_AND_CHUNKED,
        &[],
        &[],
    );
}

fn setup_cached_default_model(root: &Path) -> PathBuf {
    let output = recall(root).args(["model", "manifest"]).output().unwrap();
    assert!(output.status.success());
    let mut spec: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    for (name, key, bytes, checksum) in [
        (
            "model.gguf",
            "model_sha256",
            b"fixture GGUF".as_slice(),
            "b28d94311aea5e81429ea07fc7a4af5c118665010865bf8bd9114d17a23f0820",
        ),
        (
            "tokenizer.json",
            "tokenizer_sha256",
            b"{}".as_slice(),
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        ),
    ] {
        fs::write(root.join(name), bytes).unwrap();
        spec[key] = checksum.into();
    }
    let path = root.join("manifest.json");
    fs::write(&path, serde_json::to_vec(&spec).unwrap()).unwrap();
    path
}

#[test]
fn status_without_an_index_reports_model_availability_without_creating_the_database() {
    let dir = TempDir::new().unwrap();
    let model_dir = TempDir::new().unwrap();
    let manifest = setup_cached_default_model(model_dir.path());
    let hint = database_not_found(&dir.path().join("recall.db"));
    for cached in [false, true] {
        let mut cmd = recall(dir.path());
        if cached {
            cmd.env("RECALL_MODEL_DIR", model_dir.path())
                .arg("--model-manifest")
                .arg(&manifest);
        }
        cmd.arg("status");
        assert_text(&mut cmd, 0, "", &hint);
        assert_json(
            cmd.arg("--json"),
            &serde_json::json!({
                "data": {"embedded": 0, "model_ready": cached, "qa_chunks": 0, "sessions": 0},
                "degraded": false, "notes": [],
            }),
            &hint,
        );
        assert!(listing(dir.path()).is_empty());
    }
}

#[test]
fn doctor_without_an_index_says_to_run_recall_index() {
    let dir = TempDir::new().unwrap();
    let hint = database_not_found(&dir.path().join("recall.db"));

    assert_text(recall(dir.path()).arg("doctor"), 0, "", &hint);
    assert_json(
        recall(dir.path()).args(["doctor", "--json"]),
        &serde_json::json!({
            "data": {
                "checks": [],
                "healthy": false,
                "model_recovered": null,
                "model_recovery_retryable": null,
                "repaired": null,
            },
            "degraded": true,
            "notes": ["no index: run `recall index`"],
        }),
        &hint,
    );
    assert_eq!(listing(dir.path()), Vec::<String>::new());
}

const EXCLUDE_CURRENT_HAS_NO_EFFECT_STDERR: &str = concat!(
    "warning: --exclude-current has no effect: CLAUDE_CODE_SESSION_ID is not set\n",
    model_not_installed!(),
    "\n",
);

#[test]
fn current_session_flags_choose_the_results_and_diagnostics() {
    let dir = TempDir::new().unwrap();
    let msg = r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"hello world recall"},"timestamp":"2026-03-01T00:00:00Z"}"#;
    index_claude_sessions(dir.path(), &[("s1", &[msg]), ("s2", &[msg])]);
    for (flag, current, sessions, stderr) in [
        (None, Some("s1"), &[2][..], MODEL_NOT_INSTALLED_STDERR),
        (
            Some("--exclude-current"),
            Some("s1"),
            &[2][..],
            MODEL_NOT_INSTALLED_STDERR,
        ),
        (
            Some("--include-current"),
            Some("s1"),
            &[1, 2],
            MODEL_NOT_INSTALLED_STDERR,
        ),
        (
            Some("--only-current"),
            Some("s1"),
            &[1],
            MODEL_NOT_INSTALLED_STDERR,
        ),
        (
            Some("--exclude-current"),
            None,
            &[1, 2],
            EXCLUDE_CURRENT_HAS_NO_EFFECT_STDERR,
        ),
        (
            Some("--exclude-current"),
            Some("  "),
            &[1, 2],
            EXCLUDE_CURRENT_HAS_NO_EFFECT_STDERR,
        ),
    ] {
        let mut cmd = recall(dir.path());
        cmd.args(["search", "hello"]).args(flag);
        if let Some(id) = current {
            cmd.env("CLAUDE_CODE_SESSION_ID", id);
        }
        assert_text(&mut cmd, 0, &hello_matches(sessions), stderr);
    }
}

#[test]
fn only_current_requires_a_nonblank_session_id_even_without_an_index() {
    let dir = TempDir::new().unwrap();
    for current in [None, Some("  ")] {
        let mut cmd = recall(dir.path());
        cmd.args(["search", "hello", "--only-current"]);
        if let Some(id) = current {
            cmd.env("CLAUDE_CODE_SESSION_ID", id);
        }
        assert_text(&mut cmd, 64, "", ONLY_CURRENT_WITHOUT_A_SESSION_ID);
    }
}

#[test]
fn classify_reports_and_dry_run_previews() {
    let dir = TempDir::new().unwrap();
    let claude_dir = dir.path().join("claude");
    fs::create_dir_all(&claude_dir).unwrap();
    fs::write(
        claude_dir.join("s1.jsonl"),
        r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"<command-message>clear</command-message>"},"timestamp":"2026-03-01T00:00:00Z"}"#,
    )
    .unwrap();
    fs::write(
        claude_dir.join("human.jsonl"),
        r#"{"type":"user","message":{"role":"user","content":"hello"}}"#,
    )
    .unwrap();
    assert_eq!(
        exit_code(
            recall(dir.path())
                .env("RECALL_CLAUDE_DIR", &claude_dir)
                .arg("index")
        ),
        0,
        "index should build the DB and exit 0"
    );

    let conn = rusqlite::Connection::open(dir.path().join("recall.db")).unwrap();
    conn.execute_batch(
        "UPDATE sessions SET session_type = CASE WHEN session_id = 's1' THEN 'interactive' END",
    )
    .unwrap();
    assert_json(
        recall(dir.path()).args(["classify", "--json"]),
        &serde_json::json!({"data":{"automated":0,"classified":1,"interactive":1,"dry_run":false},
            "degraded":false,"notes":[]}),
        "",
    );
    assert_text(
        recall(dir.path()).args(["classify", "--all", "--dry-run"]),
        0,
        concat!(
            "human [interactive] hello\n",
            "s1 [automated] <command-message>clear</command-message>\n",
            "dry-run: 2 session(s) would be classified (1 automated, 1 interactive)\n",
        ),
        "",
    );
    assert_text(
        recall(dir.path()).args(["classify", "--all"]),
        0,
        "classified 2 session(s): 1 automated, 1 interactive\n",
        "",
    );
}

fn index_claude_sessions(dir: &Path, sessions: &[(&str, &[&str])]) {
    let claude_dir = dir.join("claude");
    fs::create_dir_all(&claude_dir).unwrap();
    for (name, lines) in sessions {
        fs::write(claude_dir.join(format!("{name}.jsonl")), lines.join("\n")).unwrap();
    }
    assert_eq!(
        exit_code(
            recall(dir)
                .env("RECALL_CLAUDE_DIR", &claude_dir)
                .arg("index")
        ),
        0
    );
}

fn authentication_match(session_id: &str, chunk: u64, excerpt: &str) -> serde_json::Value {
    serde_json::json!({
        "chunk": chunk,
        "excerpt": excerpt,
        "inspect": format!("recall show {session_id} --chunk {chunk} --window 3"),
        "project": "/proj",
        "session_id": session_id,
        "slug": session_id,
        "source": "claude",
        "timestamp": 1_772_323_200_000_i64,
    })
}

const AUTOMATED_EXCLUDED_NOTE: &str = "1 automated session(s) matching this search were excluded by default; use --include-automated to include them";
const AUTOMATED_OPENER: &str = r#"{"type":"user","cwd":"/other","message":{"role":"user","content":"<command-message>clear</command-message>"},"timestamp":"2026-03-01T00:00:00Z"}"#;
const AUTOMATED_AUTH_TURN: &str = r#"{"type":"user","cwd":"/other","message":{"role":"user","content":"authentication flow review"},"timestamp":"2026-03-01T00:01:00Z"}"#;
const HUMAN_AUTH: &str = r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"authentication notes"},"timestamp":"2026-03-01T00:00:00Z"}"#;
#[test]
fn search_reports_automated_matches_in_the_cli_envelope() {
    let dir = TempDir::new().unwrap();
    index_claude_sessions(
        dir.path(),
        &[
            ("auto", &[AUTOMATED_OPENER, AUTOMATED_AUTH_TURN]),
            ("human", &[HUMAN_AUTH]),
            ("human2", &[HUMAN_AUTH]),
        ],
    );
    let humans = [
        authentication_match("human", 3, "authentication notes"),
        authentication_match("human2", 4, "authentication notes"),
    ];
    for (query, filter, results, excluded) in [
        ("authentication", &[][..], &humans[..], true),
        ("authentication", &["--project", "/proj"], &humans, false),
        ("notes", &[], &humans, false),
        ("review", &[], &[], true),
    ] {
        let mut notes = vec![MODEL_NOT_INSTALLED_NOTE];
        if excluded {
            notes.push(AUTOMATED_EXCLUDED_NOTE);
        }
        assert_json(
            recall(dir.path())
                .args(["search", query, "--json"])
                .args(filter),
            &serde_json::json!({"data": {"results": results}, "degraded": true, "notes": notes}),
            MODEL_NOT_INSTALLED_STDERR,
        );
    }
    assert_text(
        recall(dir.path()).args(["search", "authentication", "--limit", "1"]),
        0,
        concat!(
            "Found 1 sessions:\n\n[1] 2026-03-01 | human | proj [claude]\n    /proj\n    ID: human\n",
            "    > authentication notes\n    inspect: recall show human --chunk 3 --window 3\n\n"
        ),
        &format!("{MODEL_NOT_INSTALLED_STDERR}note: {AUTOMATED_EXCLUDED_NOTE}\n"),
    );
}

#[cfg(unix)]
#[test]
fn read_only_index_allows_previews_until_its_wal_contains_data() {
    let dir = TempDir::new().unwrap();
    let path = dir.path();
    seed_indexed_session(path);
    for name in ["recall.db-wal", "recall.db-shm"] {
        let _ = fs::remove_file(path.join(name));
    }
    with_read_only(path, || {
        assert_text(
            recall(path).args(["search", "hello"]),
            0,
            &hello_matches(&[1]),
            MODEL_NOT_INSTALLED_STDERR,
        );
        assert_text(recall(path).arg("status"), 0, STATUS_OF_ONE_SESSION, "");
        assert_text(
            recall(path)
                .current_dir(path)
                .env("RECALL_DB", "recall.db")
                .arg("status"),
            0,
            STATUS_OF_ONE_SESSION,
            "",
        );
        assert_text(
            recall(path).args(["classify", "--all", "--dry-run"]),
            0,
            "s1 [interactive] hello world recall\ndry-run: 1 session(s) would be classified (0 automated, 1 interactive)\n",
            "",
        );
    });
    assert_eq!(listing(path), ["claude", "recall.db"]);
    fs::write(path.join("recall.db-wal"), []).unwrap();
    with_read_only(path, || {
        assert_text(recall(path).arg("status"), 0, STATUS_OF_ONE_SESSION, "")
    });
    with_stale_snapshot(path, || {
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

#[cfg(unix)]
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
    let db = dir.join("recall.db");
    let _ = fs::remove_file(db.with_file_name("recall.db-shm"));
    fs::write(db.with_file_name("recall.db-wal"), b"uncheckpointed-frames").unwrap();
}

#[cfg(unix)]
fn with_read_only(dir: &Path, check: impl FnOnce()) {
    use std::os::unix::fs::PermissionsExt;

    fs::set_permissions(dir, fs::Permissions::from_mode(0o555)).unwrap();
    let _restore = DropGuard::new(dir, |dir| {
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o755));
    });
    if !root_skip::skip_if_root(dir) {
        check();
    }
}

#[cfg(unix)]
fn with_stale_snapshot(dir: &Path, check: impl FnOnce()) {
    leave_uncheckpointed_wal(dir);
    let db = dir.join("recall.db");
    let before = fs::read(&db).unwrap();
    let files = listing(dir);
    with_read_only(dir, check);
    assert!(
        fs::read(db).unwrap() == before,
        "a read changed the database"
    );
    assert_eq!(
        fs::read(dir.join("recall.db-wal")).unwrap(),
        b"uncheckpointed-frames"
    );
    assert_eq!(listing(dir), files);
}

#[test]
fn incomplete_index_names_the_repair_and_exits_with_a_data_error() {
    let dir = TempDir::new().unwrap();
    seed_indexed_session(dir.path());
    rusqlite::Connection::open(dir.path().join("recall.db"))
        .unwrap()
        .execute_batch("DROP TABLE messages_vocab")
        .unwrap();
    assert_text(
        recall(dir.path()).arg("status"),
        65,
        "",
        "error: this index was not fully created; run `recall index` to finish it\n",
    );
}

const UNSUPPORTED_INDEX: &str = "this index's schema predates recall 0.14.0 and cannot be opened; build a new index with `recall index` at another `--db-path`, or upgrade this one by running `recall classify` from recall 0.16.1 on it";

fn seed_v0_13_index(dir: &Path) {
    rusqlite::Connection::open(dir.join("recall.db"))
        .unwrap()
        .execute_batch(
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
        )
        .unwrap();
}

#[test]
fn every_command_refuses_an_index_older_than_v0_14_with_one_message_and_leaves_the_file_as_it_was()
{
    let dir = TempDir::new().unwrap();
    seed_v0_13_index(dir.path());
    let stored = || {
        let mut names: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        names.sort();
        (names, fs::read(dir.path().join("recall.db")).unwrap())
    };
    let before = stored();
    let refusal = format!("error: {UNSUPPORTED_INDEX}\n");

    for args in [
        vec!["search", "hello"],
        vec!["status"],
        vec!["show", "s1"],
        vec!["classify", "--dry-run"],
        vec!["classify"],
    ] {
        assert_eq!(
            outcome(recall(dir.path()).args(&args)),
            (Some(65), String::new(), refusal.clone()),
            "recall {args:?}"
        );
    }
    for command in ["index", "rebuild"] {
        let (code, stdout, stderr) = outcome(recall(dir.path()).arg(command));
        assert_eq!((code, stdout.as_str()), (Some(65), ""), "recall {command}");
        assert!(stderr.ends_with(&refusal), "recall {command}: {stderr}");
    }
    let (_, doctor, _) = outcome(recall(dir.path()).arg("doctor"));
    assert!(
        doctor.contains(
            "  schema [FAIL] this index's schema predates recall 0.14.0 and cannot be opened -> build a new index with `recall index` at another `--db-path`, or upgrade this one by running `recall classify` from recall 0.16.1 on it\n"
        ),
        "{doctor}"
    );
    assert!(stored() == before, "a refused command changed the index");
}

#[cfg(unix)]
#[test]
fn stale_search_reports_empty_schema_and_empty_sessions_as_incomplete_snapshots() {
    for indexed in [false, true] {
        let dir = TempDir::new().unwrap();
        let path = dir.path();
        if indexed {
            assert_eq!(exit_code(recall(path).arg("index")), 0);
        } else {
            rusqlite::Connection::open(path.join("recall.db"))
                .unwrap()
                .execute_batch("PRAGMA journal_mode = WAL;")
                .unwrap();
        }
        with_stale_snapshot(path, || {
            assert_text(
                recall(path).args(["search", "anything"]),
                0,
                "",
                &format!("{NO_SESSIONS_INDEXED}note: {READ_ONLY_DIR_NOTE}\n"),
            );
            assert_json(
                recall(path).args(["search", "anything", "--json"]),
                &serde_json::json!({"data":{"results":[]}, "degraded":true, "notes":[READ_ONLY_DIR_NOTE]}),
                NO_SESSIONS_INDEXED,
            );
        });
    }
}

#[cfg(unix)]
#[test]
fn search_and_status_of_a_stale_snapshot_with_an_older_schema_add_the_note_to_the_error() {
    let dir = TempDir::new().unwrap();
    rusqlite::Connection::open(dir.path().join("recall.db"))
        .unwrap()
        .execute_batch(
            "PRAGMA journal_mode = WAL; CREATE TABLE sessions (session_id TEXT PRIMARY KEY);",
        )
        .unwrap();
    with_stale_snapshot(dir.path(), || {
        for args in [&["search", "anything"][..], &["status"]] {
            assert_text(
                recall(dir.path()).args(args),
                65,
                "",
                &format!("error: {UNSUPPORTED_INDEX}; {READ_ONLY_DIR_NOTE}\n"),
            );
        }
    });
}

const FOREIGN_IDENTITY_NOTE: &str = "semantic search unavailable: index embedding identity mismatch; use a separate --db-path for this model or select the matching --model-manifest; results are text-only";

#[test]
fn a_foreign_index_retains_its_bytes_and_reports_the_mismatch_on_reads_and_rebuild() {
    let dir = TempDir::new().unwrap();
    seed_indexed_session(dir.path());
    let db = dir.path().join("recall.db");
    rusqlite::Connection::open(&db)
        .unwrap()
        .execute(
            "UPDATE embedding_identity SET fingerprint = 'another model'",
            [],
        )
        .unwrap();
    let before = fs::read(&db).unwrap();
    for (args, text, data) in [
        (
            &["search", "hello"][..],
            hello_matches(&[1]),
            serde_json::json!({"results": [s1_match()]}),
        ),
        (
            &["status"],
            STATUS_OF_ONE_SESSION.to_owned(),
            status_of_one_session(),
        ),
    ] {
        let mut cmd = recall(dir.path());
        cmd.args(args);
        assert_text(
            &mut cmd,
            0,
            &text,
            &format!("note: {FOREIGN_IDENTITY_NOTE}\n"),
        );
        assert_json(
            cmd.arg("--json"),
            &serde_json::json!({"data":data,"degraded":true,"notes":[FOREIGN_IDENTITY_NOTE]}),
            "",
        );
    }
    let (code, stdout, stderr) = outcome(recall(dir.path()).arg("rebuild"));
    assert_eq!((code, stdout.as_str()), (Some(65), ""));
    assert!(stderr.ends_with("error: index embedding identity mismatch; use a separate --db-path for this model or select the matching --model-manifest\n"), "{stderr}");
    rusqlite::Connection::open(&db)
        .unwrap()
        .execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")
        .unwrap();
    assert!(fs::read(&db).unwrap() == before);
    #[cfg(unix)]
    with_stale_snapshot(dir.path(), || {
        assert_json(
            recall(dir.path()).args(["status", "--json"]),
            &serde_json::json!({
                "data": status_of_one_session(),
                "degraded": true,
                "notes": [
                    READ_ONLY_DIR_NOTE,
                    FOREIGN_IDENTITY_NOTE,
                ],
            }),
            "",
        );
    });
}

#[cfg(unix)]
#[test]
fn the_cli_integration_suite_fails_when_run_as_root() {
    root_skip::assert_root_canary();
}

#[test]
fn index_reports_parse_loss_on_json_and_human_surfaces_until_source_repair() {
    let dir = TempDir::new().unwrap();
    let claude = dir.path().join("claude");
    let codex = dir.path().join("codex");
    fs::create_dir(&claude).unwrap();
    fs::create_dir(&codex).unwrap();
    let path = claude.join("partial.jsonl");
    let good = b"{\"type\":\"user\",\"message\":{\"content\":\"secret-conversation-body\"}}\n";
    let mut contents = good.to_vec();
    contents
        .extend_from_slice(b"{broken-secret-body\n\xff\n{\"type\":\"progress\"}\n{\"message\":");
    fs::write(&path, contents).unwrap();
    fs::write(codex.join("ignored.jsonl"), "{\"type\":\"event_msg\"}\n").unwrap();
    let run = |args: &[&str]| {
        let mut cmd = recall(dir.path());
        cmd.env("RECALL_CLAUDE_DIR", &claude)
            .env("RECALL_CODEX_DIR", &codex)
            .args(args);
        cmd
    };
    let path_label = path.display();
    let notes = [
        format!(
            "{path_label}: skipped 1 invalid JSON line(s) and 1 invalid UTF-8 line(s); repair the source file, then rerun `recall index` (use `recall rebuild` if size and mtime are unchanged)"
        ),
        format!(
            "{path_label}: 1 incomplete final line(s), possibly still being written; wait for the next append, then rerun `recall index`; if the writer has stopped, repair the source file"
        ),
    ];
    let diagnostics = [serde_json::json!({
        "file_path": path, "incomplete_tail_lines": 1, "invalid_json_lines": 1,
        "invalid_utf8_lines": 1, "read_error": false, "source": "claude",
    })];
    let check_warnings = |stderr: &str| {
        assert_eq!(
            stderr
                .lines()
                .filter(|l| l.starts_with("warning: "))
                .collect::<Vec<_>>(),
            notes.each_ref().map(|note| format!("warning: {note}"))
        );
        assert!(!stderr.contains("secret-"), "{stderr}");
    };
    let parsed_with_the_excluded_codex_log_read_as_empty = [
        ONE_SESSION_PARSED_AND_CHUNKED,
        &[("files_discovered", 2), ("files_empty", 1)],
    ]
    .concat();
    let unchanged = [
        ("chunks_pending_snapshot", 1),
        ("chunks_remaining_snapshot", 1),
        ("chunks_unattempted", 1),
        ("files_discovered", 2),
        ("files_empty", 1),
        ("files_unchanged", 1),
        ("sessions_stored", 1),
    ];

    let first_text = index_stderr(&dir.path().join("text-run"), &claude);
    check_warnings(&first_text);
    assert_in_order(
        &first_text,
        "\nindex: legacy_backfill: committed",
        &notes[0],
    );
    assert_in_order(&first_text, &notes[1], "\nCreated 1 chunks\n");

    for (command, counts) in [
        (
            "index",
            parsed_with_the_excluded_codex_log_read_as_empty.as_slice(),
        ),
        ("index", unchanged.as_slice()),
        (
            "rebuild",
            parsed_with_the_excluded_codex_log_read_as_empty.as_slice(),
        ),
    ] {
        check_warnings(&assert_index_json_without_the_model(
            &mut run(&[command]),
            counts,
            &diagnostics,
            &notes,
        ));
    }
    let (code, stdout, stderr) = outcome(&mut run(&["index"]));
    assert_eq!((code, stdout), (Some(0), String::new()));
    assert!(
        stderr.contains("\n1 sessions stored; 1 file(s) with unresolved parsing diagnostics\n"),
        "{stderr}"
    );
    check_warnings(&stderr);

    fs::write(
        &path,
        [
            good.as_slice(),
            b"{\"type\":\"assistant\",\"message\":{\"content\":\"repaired-answer\"}}\n",
        ]
        .concat(),
    )
    .unwrap();
    let repaired = assert_index_json_without_the_model(
        &mut run(&["index"]),
        &[
            ("chunks_pending_snapshot", 1),
            ("chunks_reconciled_created_committed", 1),
            ("chunks_remaining_snapshot", 1),
            ("chunks_removed_committed", 1),
            ("chunks_unattempted", 1),
            ("files_discovered", 2),
            ("files_empty", 1),
            ("files_updated", 1),
            ("files_updated_committed", 1),
            ("sessions_stored", 1),
        ],
        &[],
        &[],
    );
    assert!(
        !repaired.contains("warning: ") && !repaired.contains("secret-"),
        "{repaired}"
    );
    assert_json(
        &mut run(&["show", "partial", "--json"]),
        &serde_json::json!({
            "data": {
                "messages": [
                    {"role": "user", "text": "secret-conversation-body"},
                    {"role": "assistant", "text": "repaired-answer"},
                ],
                "project": "",
                "session_id": "partial",
                "slug": "partial",
                "source": "claude",
                "timestamp": null,
            },
            "degraded": false,
            "notes": [],
        }),
        "",
    );
}

#[cfg(unix)]
#[test]
fn index_reports_real_file_read_failure_then_recovers() {
    use std::{os::unix::fs::PermissionsExt, slice};

    let dir = TempDir::new().unwrap();
    let claude = write_session(dir.path(), SESSION_LINE);
    let path = claude.join("s1.jsonl");
    let run = |verb: &str| {
        let mut cmd = recall(dir.path());
        cmd.env("RECALL_CLAUDE_DIR", &claude).arg(verb);
        cmd
    };
    let deny_read = || {
        let permissions = fs::metadata(&path).unwrap().permissions();
        let restore = DropGuard::new(&path, |p| fs::set_permissions(p, permissions).unwrap());
        fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();
        restore
    };
    let restore = deny_read();
    let note = format!(
        "{}: 1 file could not be read; check file access and UTF-8 path encoding, then rerun `recall index`; existing indexed data was retained",
        path.display()
    );
    let report = assert_index_json_without_the_model(
        &mut run("index"),
        &[("files_discovered", 1), ("files_failed", 1)],
        &[
            serde_json::json!({"file_path": path, "incomplete_tail_lines": 0, "invalid_json_lines": 0,
            "invalid_utf8_lines": 0, "read_error": true, "source": "claude"}),
        ],
        slice::from_ref(&note),
    );
    assert_eq!(
        report
            .lines()
            .filter(|l| l.starts_with("warning: "))
            .collect::<Vec<_>>(),
        [format!("warning: {note}")]
    );
    drop(restore);
    assert_index_json_without_the_model(
        &mut run("index"),
        ONE_SESSION_PARSED_AND_CHUNKED,
        &[],
        &[],
    );

    let _restore = deny_read();
    assert_eq!(exit_code(&mut run("rebuild")), 0);
    assert_text(recall(dir.path()).args(["show", "s1"]), 0, SHOW_S1, "");
}

const SESSION_LINE: &str = r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"hello world recall"},"timestamp":"2026-03-01T00:00:00Z"}"#;

fn write_session(dir: &Path, body: &str) -> PathBuf {
    let claude_dir = dir.join("claude");
    fs::create_dir_all(&claude_dir).unwrap();
    fs::write(claude_dir.join("s1.jsonl"), body).unwrap();
    claude_dir
}

fn index_stderr(dir: &Path, claude_dir: &Path) -> String {
    let out = recall(dir)
        .env("RECALL_CLAUDE_DIR", claude_dir)
        .arg("index")
        .output()
        .expect("spawn recall binary");
    assert_eq!(out.status.code(), Some(0), "index should exit 0");
    String::from_utf8_lossy(&out.stderr).into_owned()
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
fn index_logs_session_counts_for_chunk_creation_and_legacy_backfills() {
    let dir = TempDir::new().unwrap();
    let assistant = r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"editing"},{"type":"tool_use","name":"Edit","input":{"file_path":"/proj/a.rs"}}]}}"#;
    let claude = write_session(dir.path(), &format!("{SESSION_LINE}\n{assistant}"));
    fs::copy(claude.join("s1.jsonl"), claude.join("s2.jsonl")).unwrap();
    let index_logs = || {
        let (code, _, stderr) = outcome(
            recall(dir.path())
                .arg("index")
                .env("RECALL_CLAUDE_DIR", &claude)
                .env("RUST_LOG", "recall::indexer=debug")
                .env("NO_COLOR", "1"),
        );
        assert_eq!(code, Some(0), "{stderr}");
        stderr
            .lines()
            .filter_map(|line| {
                line.find("DEBUG recall::indexer")
                    .map(|start| &line[start..])
            })
            .filter(|event| event.contains("Chunking complete") || event.contains("legacy"))
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    let mut events = index_logs();
    rusqlite::Connection::open(dir.path().join("recall.db"))
        .unwrap()
        .execute_batch(
            "UPDATE sessions SET files_scanned = NULL;
         DELETE FROM session_files;
         UPDATE qa_chunks SET src_rowid_lo = NULL, src_rowid_hi = NULL;",
        )
        .unwrap();
    events.extend(index_logs());
    assert_eq!(
        events,
        [
            "DEBUG recall::indexer::chunks: Chunking complete sessions=2 batches=1 scans=1 messages=4",
            "DEBUG recall::indexer: linked legacy chunks to rowid ranges sessions=2",
            "DEBUG recall::indexer: recorded scanned files for legacy sessions sessions=2",
        ]
    );
}

#[test]
fn index_stderr_summarizes_new_and_unchanged_runs_in_order() {
    let dir = TempDir::new().unwrap();
    let claude_dir = write_session(dir.path(), SESSION_LINE);

    let first = index_stderr(dir.path(), &claude_dir);
    assert_in_order(&first, "\nIndexed 1 sessions in ", "\nCreated 1 chunks\n");

    assert_in_order(
        &first,
        "\nIndexed 1 sessions in ",
        "\nindex: chunking: started",
    );

    let second = index_stderr(dir.path(), &claude_dir);
    assert_in_order(
        &second,
        "\n1 sessions up to date\n",
        "\nChunks up to date\n",
    );
}

#[test]
fn skipped_roots_report_the_same_reason_and_remedy_in_json_and_on_stderr() {
    let dir = TempDir::new().unwrap();
    let claude = write_session(dir.path(), SESSION_LINE);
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
            "claude root could not be fully read — preserved 1 existing session(s), none deleted this run; check that the root is an absolute path and check the directory's permissions and access, then re-run `recall index` so the next full scan can reconcile any genuinely deleted sessions",
        ),
    ];
    for (root, preserved, reason, note) in cases {
        if root == absent {
            index_stderr(dir.path(), &claude);
        }
        let run = || {
            let mut cmd = recall(dir.path());
            cmd.env("RECALL_CLAUDE_DIR", root).arg("index");
            cmd
        };
        let (code, json, _) = json_outcome(run().arg("--json"));
        assert_eq!(code, Some(0));
        assert_eq!(
            json["data"]["skipped_roots"],
            serde_json::json!([{"source":"claude","preserved_sessions":preserved,"reason":reason}])
        );
        assert_eq!(
            json["notes"],
            serde_json::json!([MODEL_NOT_INSTALLED_INDEX_NOTE, note])
        );
        let (code, _, stderr) = outcome(&mut run());
        assert_eq!(code, Some(0));
        assert_eq!(
            stderr
                .lines()
                .filter(|l| *l == format!("warning: {note}"))
                .count(),
            1,
            "{stderr}"
        );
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
    let isolated = || {
        let mut cmd = recall(dir.path());
        cmd.env_remove("RECALL_CLAUDE_DIR").env("HOME", &home);
        cmd
    };
    let search_hello = || {
        let mut cmd = isolated();
        cmd.env_remove("CLAUDE_CONFIG_DIR")
            .args(["search", "hello"]);
        cmd
    };
    let found_the_session = (
        Some(0),
        hello_matches(&[1]),
        MODEL_NOT_INSTALLED_STDERR.to_owned(),
    );

    let (code, _, stderr) = outcome(
        isolated()
            .env("CLAUDE_CONFIG_DIR", &config_dir)
            .arg("index"),
    );
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(outcome(&mut search_hello()), found_the_session);

    let (code, _, stderr) = outcome(
        isolated()
            .env("CLAUDE_CONFIG_DIR", "")
            .current_dir(&work_dir)
            .arg("index"),
    );

    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(
        outcome(&mut search_hello()),
        found_the_session,
        "neither the cwd's projects/ dir nor the default root becomes the Claude root; reading either empty root in full would delete the session"
    );
    assert!(
        stderr.contains("\nwarning: claude root could not be fully read — preserved 1 existing session(s), none deleted this run; check that the root is an absolute path and check the directory's permissions and access, then re-run `recall index` so the next full scan can reconcile any genuinely deleted sessions\n"),
        "{stderr}"
    );
}

#[test]
fn classify_warns_once_when_a_session_source_is_missing() {
    let dir = TempDir::new().unwrap();
    let claude_dir = write_session(dir.path(), SESSION_LINE);
    index_stderr(dir.path(), &claude_dir);
    fs::remove_file(claude_dir.join("s1.jsonl")).unwrap();

    assert_text(
        recall(dir.path()).args(["classify", "--all"]),
        0,
        "classified 0 session(s): 0 automated, 0 interactive\n",
        "warning: provenance unavailable (missing file): 1 session(s); existing labels retained, unclassified rows use first-turn fallback\n",
    );
}

#[test]
fn recall_search_with_a_not_query_returns_only_the_sessions_without_the_excluded_word() {
    let dir = TempDir::new().unwrap();
    let wanted = user_line("authentication notes", "2026-03-01T00:00:00Z");
    let excluded = user_line(
        "authentication and deployment notes",
        "2026-03-01T00:00:00Z",
    );
    let unrelated = user_line("checklist for release", "2026-03-01T00:00:00Z");
    index_claude_sessions(
        dir.path(),
        &[
            ("wanted", &[wanted.as_str()]),
            ("excluded", &[excluded.as_str()]),
            ("unrelated", &[unrelated.as_str()]),
        ],
    );

    assert_text(
        recall(dir.path()).args(["search", "authentication NOT deployment"]),
        0,
        concat!(
            "Found 1 sessions:\n",
            "\n",
            "[1] 2026-03-01 | wanted | proj [claude]\n",
            "    /proj\n",
            "    ID: wanted\n",
            "    > authentication notes\n",
            "    inspect: recall show wanted --chunk 3 --window 3\n",
            "\n",
        ),
        MODEL_NOT_INSTALLED_STDERR,
    );
}

const INCOMPLETE_RESULTS_NOTE: &str = "results may be incomplete: some matched sessions that could have ranked in these results were excluded because their index rows were unreadable or carry an unrecognized source; for unreadable rows, run `recall index` to rebuild";

fn user_line(text: &str, timestamp: &str) -> String {
    format!(
        r#"{{"type":"user","cwd":"/proj","message":{{"role":"user","content":"{text}"}},"timestamp":"{timestamp}"}}"#
    )
}

#[test]
fn search_with_limit_one_prints_the_first_result_of_the_default_limit() {
    let dir = TempDir::new().unwrap();
    let older = user_line("authentication notes", "1970-01-01T00:00:00Z");
    let newest = user_line("authentication notes", "2999-01-01T00:00:00Z");
    index_claude_sessions(
        dir.path(),
        &[
            ("a1", &[&older]),
            ("a2", &[&older]),
            ("a3", &[&older]),
            ("a4", &[&older]),
            ("a5", &[&older]),
            ("z-newest", &[&newest]),
        ],
    );

    let ranked = [
        ("z-newest", 6, 32_472_144_000_000_i64),
        ("a1", 1, 0),
        ("a2", 2, 0),
        ("a3", 3, 0),
        ("a4", 4, 0),
        ("a5", 5, 0),
    ]
    .map(|(id, chunk, timestamp)| {
        let mut result = authentication_match(id, chunk, "authentication notes");
        result["timestamp"] = timestamp.into();
        result
    });
    for (limit, results) in [(&[][..], &ranked[..]), (&["--limit", "1"], &ranked[..1])] {
        assert_json(
            recall(dir.path())
                .args(["search", "authentication", "--json"])
                .args(limit),
            &serde_json::json!({"data": {"results": results}, "degraded": true, "notes": [MODEL_NOT_INSTALLED_NOTE]}),
            MODEL_NOT_INSTALLED_STDERR,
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
        let dir = TempDir::new().unwrap();
        let line = |text| user_line(text, "2026-03-01T00:00:00Z");
        index_claude_sessions(
            dir.path(),
            &[("valid", &[&line(valid)]), ("weird", &[&line(weird)])],
        );
        assert_eq!(
            rusqlite::Connection::open(dir.path().join("recall.db"))
                .unwrap()
                .execute(
                    "UPDATE sessions SET source = 'gemini' WHERE session_id = 'weird'",
                    []
                )
                .unwrap(),
            1
        );
        let mut command = recall(dir.path());
        command.args(["search", "authentication", "--limit", "1"]);
        let mut notes = vec![MODEL_NOT_INSTALLED_NOTE];
        let mut warnings = MODEL_NOT_INSTALLED_STDERR.to_owned();
        if incomplete {
            notes.push(INCOMPLETE_RESULTS_NOTE);
            warnings.push_str(&format!("note: {INCOMPLETE_RESULTS_NOTE}\n"));
        }
        let text = format!(
            "Found 1 sessions:\n\n[1] 2026-03-01 | valid | proj [claude]\n    /proj\n    ID: valid\n    > {valid}\n    inspect: recall show valid --chunk 1 --window 3\n\n"
        );
        // The unknown-source trace can race the loader's missing-model message.
        let without_trace = |stderr: &str| {
            let trace = stderr
                .split_inclusive('\n')
                .find(|line| line.contains("matching sessions skipped"))
                .unwrap();
            stderr.replacen(trace, "", 1)
        };
        let (code, stdout, stderr) = outcome(&mut command);
        assert_eq!(
            (code, stdout, without_trace(&stderr)),
            (Some(0), text, warnings)
        );
        if incomplete {
            assert!(stderr.ends_with(&format!("note: {INCOMPLETE_RESULTS_NOTE}\n")));
        }
        let (code, envelope, stderr) = json_outcome(command.arg("--json"));
        assert_eq!(code, Some(0));
        assert_eq!(
            envelope,
            serde_json::json!({"data": {"results": [authentication_match("valid", 1, valid)]}, "degraded": true, "notes": notes})
        );
        assert_eq!(without_trace(&stderr), MODEL_NOT_INSTALLED_STDERR);
    }
}
