use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

pub fn isolated_cli(dir: &Path, db: &str, model: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_recall"));
    cmd.env("RECALL_DB", dir.join(db))
        .env("RECALL_MODEL_DIR", dir.join(model))
        .env_remove("RECALL_MODEL_MANIFEST")
        .env("RECALL_CLAUDE_DIR", dir.join("claude"))
        .env("RECALL_CODEX_DIR", dir.join("codex"))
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

pub fn outcome(cmd: &mut Command) -> (Option<i32>, String, String) {
    let out = cmd.output().expect("spawn recall binary");
    (
        out.status.code(),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

#[track_caller]
pub fn output_at(cmd: &mut Command, expected_code: i32) -> (String, String) {
    let (code, stdout, stderr) = outcome(cmd);
    assert_eq!(code, Some(expected_code), "{cmd:?}: {stderr}");
    (stdout, stderr)
}

#[track_caller]
pub fn json_output(cmd: &mut Command) -> (serde_json::Value, String) {
    let (stdout, stderr) = output_at(cmd.arg("--json"), 0);
    let envelope = stdout
        .strip_suffix('\n')
        .filter(|line| !line.contains('\n'))
        .and_then(|line| serde_json::from_str(line).ok())
        .unwrap_or_else(|| {
            panic!("stdout should be one JSON line; stdout {stdout:?}, stderr {stderr:?}")
        });
    (envelope, stderr)
}

pub fn manifest(cmd: &mut Command) -> serde_json::Value {
    let (text, _) = output_at(cmd.args(["model", "manifest"]), 0);
    serde_json::from_str(&text).unwrap()
}

pub fn write_sessions(dir: &Path, sessions: &[(&str, &str)]) -> PathBuf {
    let claude_dir = dir.join("claude");
    fs::create_dir_all(&claude_dir).unwrap();
    for (name, contents) in sessions {
        fs::write(claude_dir.join(format!("{name}.jsonl")), contents).unwrap();
    }
    claude_dir
}
