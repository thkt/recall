use rusqlite::Connection;
use serde_json::{Value, json};
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
};
use tempfile::TempDir;

#[path = "support/permissions.rs"]
mod permissions;
#[path = "support/query_cases.rs"]
mod query_cases;
#[path = "support/static_model.rs"]
mod static_model;
use permissions::temporary_mode;
use query_cases::ids;
#[path = "model_cli/errors.rs"]
mod errors;
#[path = "model_cli/index.rs"]
mod index;
#[path = "model_cli/search.rs"]
mod search;
#[path = "model_cli/show.rs"]
mod show;

struct Cli {
    root: TempDir,
    db: PathBuf,
    claude: PathBuf,
    codex: PathBuf,
}

impl Cli {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let db = root.path().join("recall.db");
        let claude = root.path().join("claude");
        let codex = root.path().join("codex");
        fs::create_dir(&claude).unwrap();
        fs::create_dir(&codex).unwrap();
        Self {
            root,
            db,
            claude,
            codex,
        }
    }

    fn command(&self, args: &[&str]) -> Command {
        let binary = env::var_os("RECALL_TEST_BINARY")
            .unwrap_or_else(|| env!("CARGO_BIN_EXE_recall").into());
        let mut cmd = Command::new(binary);
        cmd.args(args)
            .env_clear()
            .current_dir(self.root.path())
            .env("HOME", self.root.path())
            .env("RECALL_DB", &self.db)
            .env("RECALL_MODEL_DIR", self.root.path().join("missing"))
            .env("RECALL_CLAUDE_DIR", &self.claude)
            .env("RECALL_CODEX_DIR", &self.codex);
        if let Some(path) = env::var_os("LLVM_PROFILE_FILE") {
            cmd.env("LLVM_PROFILE_FILE", path);
        }
        cmd
    }

    #[track_caller]
    fn manifest(&self, args: &[&str]) -> Value {
        let (out, _) = output(self.command(args).args(["model", "manifest"]), 0);
        serde_json::from_str(&out).unwrap()
    }

    #[track_caller]
    fn run(&self, args: &[&str]) -> Value {
        envelope(&mut self.command(args))["data"].take()
    }

    #[track_caller]
    fn raw(&self, args: &[&str]) -> (String, String) {
        output(&mut self.command(args), 0)
    }

    #[track_caller]
    fn error(&self, args: &[&str], code: i32) -> String {
        string(&failure(&mut self.command(args), code)["error"]["message"]).to_owned()
    }

    #[track_caller]
    fn search(&self, args: &[&str]) -> Vec<Value> {
        let mut response = envelope(self.command(&["search"]).args(args));
        let Value::Array(results) = response["data"]["results"].take() else {
            panic!("expected search results");
        };
        results
    }

    #[track_caller]
    fn one(&self, args: &[&str]) -> Value {
        let [hit] = self
            .search(args)
            .try_into()
            .expect("expected exactly one result");
        hit
    }

    fn log(&self, id: &str) -> PathBuf {
        self.claude.join(format!("{id}.jsonl"))
    }

    fn pairs(&self, id: &str, pairs: &[(&str, &str)]) {
        let mut file = fs::File::create(self.log(id)).unwrap();
        for (question, answer) in pairs {
            writeln!(
                file,
                "{}\n{}",
                turn("user", question),
                turn("assistant", answer)
            )
            .unwrap();
        }
    }

    fn connect(&self) -> Connection {
        Connection::open(&self.db).unwrap()
    }

    fn sql(&self, statement: &str) {
        self.connect().execute_batch(statement).unwrap();
    }
}

#[track_caller]
fn output(cmd: &mut Command, code: i32) -> (String, String) {
    let result = cmd.output().unwrap();
    let err = String::from_utf8(result.stderr).unwrap();
    assert!(!err.contains("secret-"));
    assert_eq!(result.status.code(), Some(code), "{cmd:?} {err}");
    if code != 0 {
        assert!(result.stdout.is_empty() && !err.is_empty());
    }
    (String::from_utf8(result.stdout).unwrap(), err)
}

#[track_caller]
fn failure(cmd: &mut Command, code: i32) -> Value {
    let (_, err) = output(cmd, code);
    let report: Value = serde_json::from_str(err.lines().last().unwrap()).unwrap();
    let error = &report["error"];
    assert_eq!(
        error["code"],
        match code {
            64 => "USAGE_ERROR",
            65 => "DATA_ERROR",
            74 => "IO_ERROR",
            75 => "TEMP_FAILURE",
            _ => panic!("{code}"),
        }
    );
    assert_eq!(error["retryable"], code == 75);
    assert!(!string(&error["message"]).is_empty());
    report
}

#[track_caller]
fn envelope(cmd: &mut Command) -> Value {
    let (out, _) = output(cmd, 0);
    let value: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(value.as_object().unwrap().len(), 3);
    assert!(value.get("data").is_some());
    let warned = value["notes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|note| !string(note).contains("automated session(s) matching"));
    assert_eq!(value["degraded"], warned, "{value}");
    value
}

fn string(value: &Value) -> &str {
    value.as_str().unwrap()
}

fn turn(role: &str, text: &str) -> Value {
    json!({"type":role,"message":{"content":text}})
}

fn inspect(hit: &Value) -> Vec<&str> {
    string(&hit["inspect"])
        .strip_prefix("recall ")
        .unwrap()
        .split_whitespace()
        .collect()
}

fn texts(data: &Value) -> Vec<&str> {
    data["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| string(&m["text"]))
        .collect()
}

fn stage_model(c: &Cli) -> PathBuf {
    use itertools::Itertools;
    use sha2::{Digest, Sha256};

    let root = c.root.path();
    let mut spec = c.manifest(&[]);
    let width = usize::try_from(spec["dimensions"].as_u64().unwrap()).unwrap();
    let mut data = vec![0_u8; 4 * width * 2];
    for (row, column) in [0, 1, 1, 2].into_iter().enumerate() {
        let offset = (row * width + column) * 2;
        data[offset..offset + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    }
    let tensor = json!({"dtype": "F16", "shape": [4, width], "data_offsets": [0, data.len()]});
    let model = static_model::safetensors(&tensor, &data);
    let tokenizer = static_model::tokenizer_json(false).to_string();
    fs::write(root.join("model.safetensors"), &model).unwrap();
    fs::write(root.join("tokenizer.json"), &tokenizer).unwrap();
    spec["model_sha256"] = json!(format!("{:02x}", Sha256::digest(model).iter().format("")));
    spec["tokenizer_sha256"] = json!(format!(
        "{:02x}",
        Sha256::digest(tokenizer).iter().format("")
    ));
    let manifest = root.join("manifest.json");
    fs::write(&manifest, spec.to_string()).unwrap();
    manifest
}

#[test]
fn packaged_cli_contract() {
    let c = Cli::new();
    let root = c.root.path();
    let manifest = stage_model(&c);
    let run = |args: &[&str], model_dir: &Path| {
        envelope(
            c.command(args)
                .env("RECALL_MODEL_MANIFEST", &manifest)
                .env("RECALL_MODEL_DIR", model_dir),
        )
    };
    c.pairs("decoy", &[("extra", "extra")]);
    c.pairs("greeting", &[("hello", "hello")]);
    assert_eq!(run(&["index"], root)["data"]["embedded"], 2);
    assert_eq!(
        run(&["search", r#""hello""#], root)["data"]["results"][0]["session_id"],
        "greeting"
    );
    let query = ["search", "world"];
    assert_eq!(
        run(&query, &root.join("missing"))["data"]["results"],
        json!([])
    );
    let result = run(&query, root);
    assert_eq!(result["degraded"], false);
    assert_eq!(result["data"]["results"][0]["session_id"], "greeting");
    assert_eq!(
        texts(&run(&["show", "greeting"], root)["data"]),
        ["hello", "hello"]
    );

    c.sql("UPDATE embedding_identity SET fingerprint = 'previous tokenizer'");
    let fallback = run(&query, root);
    assert_eq!(fallback["degraded"], true);
    assert!(
        fallback["notes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|note| string(note).contains("identity mismatch"))
    );
    assert_eq!(fallback["data"]["results"], json!([]));
    assert_eq!(
        run(&["search", "hello"], root)["data"]["results"][0]["session_id"],
        "greeting"
    );
}

#[test]
#[ignore = "requires RECALL_TEST_MODEL_DIR"]
fn public_model_cli_contract() {
    let c = Cli::new();
    let model = env::var_os("RECALL_TEST_MODEL_DIR").unwrap();
    let run = |args: &[&str]| {
        let mut response = envelope(c.command(args).env("RECALL_MODEL_DIR", &model));
        assert_eq!(response["degraded"], false, "{response}");
        response["data"].take()
    };
    c.pairs(
        "password",
        &[(
            "How do I reset a forgotten password?",
            "Open the sign-in page and choose the reset link.",
        )],
    );
    c.pairs(
        "bread",
        &[(
            "What hydration should a sourdough starter have?",
            "Feed it equal weights of flour and water.",
        )],
    );
    let query = "locked out after losing credentials";
    output(
        c.command(&["model", "download"])
            .env("RECALL_MODEL_DIR", &model),
        0,
    );
    assert_eq!(run(&["index"])["embedded"], 2);
    assert!(c.search(&[query]).is_empty());
    let hits = run(&["search", query]);
    assert_eq!(hits["results"][0]["session_id"], "password");
    let spec = c.root.path().join("archived.json");
    fs::write(&spec, c.manifest(&[]).to_string()).unwrap();
    assert_eq!(
        run(&["--model-manifest", spec.to_str().unwrap(), "search", query]),
        hits
    );
    assert_eq!(run(&["doctor"])["healthy"], true);
    assert_eq!(run(&["status"])["embedded"], 2);
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(c.log("bread"))
        .unwrap();
    writeln!(file, "{}", turn("user", "Flour?")).unwrap();
    assert_eq!(c.run(&["index"])["preserved_embedded"], 1);
    assert_eq!(run(&["index"])["embedded"], 1);
    assert_eq!(c.run(&["status"])["embedded"], 3);
}

#[test]
fn transfer_across_independent_indexes() {
    let a = Cli::new();
    let b = Cli::new();
    let import = || b.run(&["import", "archive"]);
    let archive = b.root.path().join("archive");
    let export = || {
        a.run(&["index"]);
        let data = a.raw(&["export"]).0;
        fs::write(&archive, &data).unwrap();
        data
    };
    let first = ("where", "orionnebula");
    a.pairs("remote", &[first]);
    let old = export();
    assert_eq!(import()["imported"], 1);
    assert_eq!(import()["skipped"], 1);
    assert_eq!(b.one(&["orionnebula"])["session_id"], "remote");
    a.pairs("remote", &[first, ("next", "saturnrings")]);
    export();
    assert_eq!(import()["imported"], 1);
    fs::write(&archive, old).unwrap();
    assert_eq!(import()["skipped"], 1);
    a.pairs("remote", &[("different", "history")]);
    export();
    assert_eq!(import()["conflicts"], 1);
    b.pairs("local", &[("local", "answer")]);
    b.run(&["index"]);
    assert_eq!(
        texts(&b.run(&["show", "remote"])),
        ["where", "orionnebula", "next", "saturnrings"]
    );
    let local = b.raw(&["export"]).0;
    assert_eq!(
        serde_json::from_str::<Value>(&local).unwrap()["session_id"],
        "local"
    );
}

#[test]
fn transfer_rolls_back_malformed_input_and_protects_imports_from_local_conflicts() {
    let a = Cli::new();
    let b = Cli::new();
    a.pairs("shared", &[("remote", "kept")]);
    a.run(&["index"]);
    let data = a.raw(&["export"]).0;
    let archive = b.root.path().join("archive");
    b.pairs("other", &[("local", "intact")]);
    b.run(&["index"]);
    fs::write(&archive, format!("{data}{{")).unwrap();
    assert!(
        !b.command(&["import", "archive"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(b.search(&["remote"]).is_empty());
    fs::write(&archive, data).unwrap();
    assert_eq!(b.run(&["import", "archive"])["imported"], 1);
    b.pairs("shared", &[("remote", "kept")]);
    b.run(&["index"]);
    assert!(!b.raw(&["export"]).0.contains("shared"));
    b.pairs("shared", &[("local", "fork")]);
    assert_eq!(b.run(&["index"])["preserved_embedded"], 0);
    assert_eq!(texts(&b.run(&["show", "shared"])), ["remote", "kept"]);
    assert_eq!(texts(&b.run(&["show", "other"])), ["local", "intact"]);
}

#[test]
fn transfer_keeps_local_continuations_when_the_log_disappears_or_forks() {
    let a = Cli::new();
    let b = Cli::new();
    let first = ("question", "original");
    a.pairs("shared", &[first]);
    a.run(&["index"]);
    fs::write(b.root.path().join("archive"), a.raw(&["export"]).0).unwrap();
    b.run(&["import", "archive"]);
    b.pairs("shared", &[first, ("next", "continued")]);
    b.run(&["index"]);
    let expected = ["question", "original", "next", "continued"];
    assert_eq!(texts(&b.run(&["show", "shared"])), expected);
    fs::remove_file(b.log("shared")).unwrap();
    b.run(&["index"]);
    assert_eq!(texts(&b.run(&["show", "shared"])), expected);
    b.pairs("shared", &[("fork", "different")]);
    b.run(&["index"]);
    assert_eq!(texts(&b.run(&["show", "shared"])), expected);
    assert_eq!(b.raw(&["export"]).0, "");
}

#[test]
fn transfer_retains_subagent_parent() {
    let a = Cli::new();
    let b = Cli::new();
    let parent = "11111111-1111-4111-8111-111111111111";
    let dir = a.claude.join(parent).join("subagents");
    fs::create_dir_all(&dir).unwrap();
    let question = json!({"type":"user","sessionId":parent,"agentId":"example","isSidechain":true,"message":{"content":"nebulaexample"}});
    fs::write(dir.join("agent-example.jsonl"), format!("{question}\n")).unwrap();
    a.run(&["index"]);
    let query = ["nebulaexample", "--include-automated"];
    assert_eq!(a.one(&query)["parent_session_id"], parent);
    fs::write(b.root.path().join("archive"), a.raw(&["export"]).0).unwrap();
    b.run(&["import", "archive"]);
    assert_eq!(b.one(&query)["parent_session_id"], parent);
}

#[test]
fn export_accepts_a_closed_pipe() {
    use std::io::pipe;
    let a = Cli::new();
    a.pairs("small", &[("question", "answer")]);
    a.run(&["index"]);
    let (reader, writer) = pipe().unwrap();
    drop(reader);
    assert!(
        a.command(&["export"])
            .stdout(writer)
            .status()
            .unwrap()
            .success()
    );
}

#[test]
fn transfer_export_requires_an_index() {
    let cli = Cli::new();
    for _ in 0..2 {
        assert!(cli.error(&["export"], 64).contains("recall index"));
        fs::write(&cli.db, []).unwrap();
    }
}

#[test]
fn transfer_invalid_records_are_data_errors() {
    let cli = Cli::new();
    cli.pairs("example", &[("hello", "world")]);
    cli.run(&["index"]);
    let valid: Value = serde_json::from_str(&cli.raw(&["export"]).0).unwrap();
    for invalid in [b"\xff".as_slice(), b"\n"] {
        fs::write(cli.root.path().join("input"), invalid).unwrap();
        assert!(cli.error(&["import", "input"], 65).contains("line 1"));
    }
    for (key, value) in [
        ("version", json!(2)),
        ("session_id", json!("")),
        ("session_id", json!("bad\nid")),
        ("parent_session_id", json!("bad/path")),
    ] {
        let mut row = valid.clone();
        row[key] = value;
        fs::write(cli.root.path().join("input"), format!("{valid}\n{row}")).unwrap();
        assert!(cli.error(&["import", "input"], 65).contains("line 2"));
    }
}

#[test]
fn transfer_deduplicates_file_paths_and_rejects_source_conflicts() {
    let a = Cli::new();
    let b = Cli::new();
    a.pairs("example", &[("hello", "world")]);
    a.run(&["index"]);
    let mut row: Value = serde_json::from_str(&a.raw(&["export"]).0).unwrap();
    row["scanned_files"] = json!(["x.rs", "y.rs", "x.rs"]);
    let path = b.root.path().join("input");
    fs::write(&path, row.to_string()).unwrap();
    assert_eq!(b.run(&["import", "input"])["imported"], 1);
    assert_eq!(b.one(&["hello", "--file", "x.rs"])["session_id"], "example");
    row["source"] = json!("codex");
    fs::write(path, row.to_string()).unwrap();
    assert_eq!(b.run(&["import", "input"])["conflicts"], 1);
    assert_eq!(b.one(&["hello"])["source"], "claude");
}
