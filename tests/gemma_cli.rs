use serde_json::{Value, json};
use std::{env, fs, path::Path, process::Command};
use tempfile::TempDir;

#[path = "support/child.rs"]
mod child;

#[path = "support/cli.rs"]
mod cli;
use cli::outcome;

fn cli(root: &Path) -> Command {
    cli::isolated_cli(root, "index.db", "model")
}
fn public_model_cli(root: &Path) -> Command {
    let mut command = cli(root);
    let artifacts =
        env::var_os("RECALL_GEMMA_TEST_ARTIFACT_DIR").expect("explicit public model directory");
    command.env("RECALL_MODEL_DIR", artifacts);
    command
}
fn public_json(root: &Path, args: &[&str]) -> Value {
    cli::json_output(public_model_cli(root).args(args)).0
}

fn write_session(root: &Path, id: &str, question: &str, answer: &str) {
    let user = json!({"type":"user","cwd":"/fixture","message":{"role":"user","content":question},"timestamp":"2026-03-01T00:00:00Z"});
    let assistant = json!({"type":"assistant","message":{"role":"assistant","content":answer}});
    cli::write_sessions(root, &[(id, &format!("{user}\n{assistant}\n"))]);
}

fn fixture(root: &Path) {
    write_session(
        root,
        "public",
        "quokka rollback instructions",
        "Keep the previous database for rollback.",
    );
}

#[test]
fn manifest_validation_and_cache_failures_are_explicit() {
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    let original = cli::manifest(&mut cli(root));
    let path = root.join("manifest.json");
    let with_manifest =
        |args: &[&str]| outcome(cli(root).arg("--model-manifest").arg(&path).args(args));
    for (field, invalid) in [
        ("model_sha256", json!("not a checksum")),
        ("tokenizer_sha256", json!("A".repeat(64))),
        ("dimensions", json!(1024)),
        ("revision", json!("main")),
        ("tokenizer_revision", json!("main")),
        ("max_tokens", json!(0)),
        ("overlap_tokens", json!(0)),
        ("model_id", json!("")),
        ("pooling", json!("max")),
        ("implementation", json!("other")),
        ("bindings_revision", json!("0".repeat(40))),
        ("backend_revision", json!("0".repeat(40))),
        ("model_url", json!("http://example.invalid/model")),
        ("tokenizer_url", json!("http://example.invalid/tokenizer")),
        ("unknown_option", json!(true)),
    ] {
        let mut spec = original.clone();
        spec[field] = invalid;
        fs::write(&path, serde_json::to_vec(&spec).unwrap()).unwrap();
        let (code, stdout, stderr) = with_manifest(&["model", "manifest"]);
        assert_eq!(code, Some(65), "invalid manifest field accepted: {field}");
        assert!(
            stderr.starts_with("error: invalid model manifest: "),
            "{field}: {stderr}"
        );
        assert!(stdout.is_empty(), "{field}");
        assert!(!root.join("index.db").exists());
    }
    assert_eq!(with_manifest(&["index"]).0, Some(65));
    assert!(!root.join("index.db").exists());
    fs::write(&path, serde_json::to_vec(&original).unwrap()).unwrap();
    assert_eq!(
        cli::manifest(cli(root).arg("--model-manifest").arg(&path)),
        original
    );
    fixture(root);
    assert_eq!(outcome(cli(root).arg("index")).0, Some(0));
    fs::create_dir(root.join("model")).unwrap();
    fs::write(root.join("model/model.gguf"), b"not weights").unwrap();
    fs::write(root.join("model/tokenizer.json"), b"not a tokenizer").unwrap();
    let out = cli::json_output(cli(root).args(["search", "quokka"])).0;
    assert_eq!(out["degraded"], true);
    assert!(out["data"]["results"].as_array().unwrap().len() == 1);
    let mut spec = original;
    spec["model_url"] = json!("https://127.0.0.1:9/model.gguf");
    fs::write(&path, serde_json::to_vec(&spec).unwrap()).unwrap();
    assert_eq!(with_manifest(&["model", "download"]).0, Some(75));
    assert_eq!(
        fs::read(root.join("model/model.gguf")).unwrap(),
        b"not weights"
    );
}

#[test]
#[ignore = "requires explicitly staged pinned public artifacts; runs under CI coverage"]
fn public_model_cli_contract() {
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    fixture(root);
    let (status, _, stderr) = outcome(public_model_cli(root).args(["model", "download"]));
    let probe = match status {
        Some(0) => "success",
        Some(70) if stderr.contains("backend unavailable") => "backend unavailable",
        Some(75) if stderr.contains("isolated model probe timed out") => "timeout",
        status => panic!("unexpected public-model download/probe result {status:?}: {stderr}"),
    };
    let check_state = |output: &Value| {
        if output["degraded"]
            .as_bool()
            .expect("boolean degraded status")
        {
            assert!(
                output["notes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|n| n.as_str().unwrap().contains("embedding model unavailable")),
                "missing model-unavailable note: {output}"
            );
        }
    };
    let indexed = public_json(root, &["index"]);
    check_state(&indexed);
    assert_eq!(
        indexed["data"]["embedded"].as_u64().unwrap() > 0,
        indexed["degraded"] == false
    );
    let first = public_json(root, &["search", "quokka"]);
    check_state(&first);
    assert_eq!(first["data"]["results"].as_array().unwrap().len(), 1);
    let spec = cli::manifest(&mut cli(root));
    let path = root.join("archived.json");
    fs::write(&path, serde_json::to_vec(&spec).unwrap()).unwrap();
    let again = cli::json_output(
        public_model_cli(root)
            .arg("--model-manifest")
            .arg(&path)
            .args(["search", "quokka"]),
    )
    .0;
    check_state(&again);
    assert_eq!(first["data"], again["data"]);
    let (status, _, _) = outcome(
        public_model_cli(root)
            .env("__RECALL_GEMMA_PROBE", "1")
            .env("__RECALL_GEMMA_SPEC", "{}"),
    );
    assert_eq!(status, Some(1));
    println!(
        "public model CLI: download probe={probe}; index degraded={}; search degraded={}; isolated index and archived manifest verified",
        indexed["degraded"], first["degraded"]
    );
}

#[test]
#[ignore = "requires explicitly staged pinned public artifacts; runs under CI coverage"]
fn public_model_cli_contract_no_shared_word_ranks_target_first_if_index_is_healthy_else_empty() {
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    write_session(
        root,
        "password",
        "How do I reset a forgotten password?",
        "Open the sign-in page and choose the reset link.",
    );
    write_session(
        root,
        "bread",
        "What hydration should a sourdough starter have?",
        "Feed it equal weights of flour and water.",
    );
    let query = "locked out after losing credentials";
    let indexed = public_json(root, &["index"]);
    let keyword = cli::json_output(cli(root).args(["search", query])).0;
    assert_eq!(
        keyword["data"]["results"],
        json!([]),
        "no word of the query occurs in either session"
    );
    let result = public_json(root, &["search", query]);
    let hits = result["data"]["results"].as_array().unwrap();
    let ids: Vec<_> = hits
        .iter()
        .map(|hit| hit["session_id"].as_str().unwrap())
        .collect();
    let degraded = indexed["degraded"].as_bool().unwrap();
    assert_eq!(ids.first().copied(), (!degraded).then_some("password"));
    println!(
        "public model CLI: index degraded={degraded}; query without a shared word found {ids:?}"
    );
}

#[test]
#[ignore = "requires explicitly staged public artifacts and a GPU"]
fn resident_model_indexes_an_append_before_semantic_search() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;

    let dir = TempDir::new_in("/tmp").unwrap();
    let root = dir.path();
    fixture(root);
    let initial = public_json(root, &["index"]);
    assert_eq!(initial["degraded"], false);
    let mut server = child::spawn(
        public_model_cli(root)
            .args(["model", "serve"])
            .stderr(Stdio::piped()),
    );
    let ready = BufReader::new(server.stderr.take().unwrap())
        .lines()
        .map(Result::unwrap)
        .any(|line| line.starts_with("Model ready"));
    assert!(ready);
    let mut log = fs::OpenOptions::new()
        .append(true)
        .open(root.join("claude/public.jsonl"))
        .unwrap();
    writeln!(log, r#"{{"type":"user","message":{{"role":"user","content":"How do I reset a forgotten password?"}}}}"#).unwrap();
    let (indexed, stderr) = cli::json_output(public_model_cli(root).args(["index", "--verbose"]));
    assert!(stderr.contains("using resident embedding model"));
    assert_eq!(indexed["degraded"], false);
    assert_eq!(indexed["data"]["embedded"], 1);
    assert_eq!(
        indexed["data"]["observations"]["counts"]["embeddings_reused_committed"],
        1
    );
    drop(server);
    for query in ["forgotten password", "locked out after losing credentials"] {
        let result = public_json(root, &["search", query]);
        assert_eq!(result["degraded"], false);
        let first = &result["data"]["results"][0];
        assert_eq!(first["session_id"], "public");
        assert!(
            first["excerpt"]
                .as_str()
                .unwrap()
                .contains("forgotten password")
        );
    }
    assert_eq!(public_json(root, &["index"])["degraded"], false);
}
