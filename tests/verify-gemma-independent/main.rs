//! Exercise a standalone recall binary and inspect persisted vectors independently.
//! The candidate changes the document prefix. This tests migration and rollback;
//! retrieval quality for new weights requires separate paired evaluations.
//!
//! Set `RECALL_GEMMA_TEST_ARTIFACT_DIR` and an unused `RECALL_GEMMA_TEST_WORK_DIR`,
//! then run `cargo test --test verify-gemma-independent -- --ignored`.
//! Set `RECALL_TEST_BINARY` to verify a separately built executable.
use anyhow::{Context, Result, bail, ensure};
use rusqlite::{
    Connection,
    ffi::{SQLITE_OK, sqlite3, sqlite3_api_routines, sqlite3_auto_extension},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::env;
use std::{
    ffi::c_char,
    fmt::Write as _,
    fs::{self, File},
    io::{BufRead, BufReader},
    mem::transmute,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};
mod fixtures;

fn digest(path: &Path) -> Result<String> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut hash = Sha256::new();
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            break;
        }
        hash.update(buf);
        let n = buf.len();
        reader.consume(n);
    }
    let mut text = String::with_capacity(64);
    for b in hash.finalize() {
        write!(text, "{b:02x}")?;
    }
    Ok(text)
}

fn command(root: &Path, model: &Path, db: Option<&Path>, manifest: Option<&Path>) -> Command {
    let mut child = Command::new(root.join("recall"));
    child.arg("--json");
    if let Some(path) = db {
        child.arg("--db-path").arg(path);
    }
    if let Some(path) = manifest {
        child.arg("--model-manifest").arg(path);
    }
    for key in [
        "RECALL_DB",
        "RECALL_MODEL_MANIFEST",
        "CLAUDE_CODE_SESSION_ID",
        "__RECALL_GEMMA_PROBE",
        "__RECALL_GEMMA_SPEC",
    ] {
        child.env_remove(key);
    }
    child
        .env("RECALL_MODEL_DIR", model)
        .env("RECALL_CLAUDE_DIR", root.join("claude"))
        .env("RECALL_CODEX_DIR", root.join("codex"))
        .env("RECALL_CODEX_ARCHIVED_DIR", "")
        .env("HF_HOME", root.join("empty-hf"))
        .env("XDG_DATA_HOME", root.join("default-data"));
    child
}
fn invoke(
    logs: &Path,
    calls: &mut Vec<Value>,
    name: &str,
    cmd: &mut Command,
    expected: i32,
) -> Result<Value> {
    let out = logs.join(format!("{name}.stdout"));
    let err = logs.join(format!("{name}.stderr"));
    let start = Instant::now();
    let mut child = cmd
        .stdout(File::create(&out)?)
        .stderr(File::create(&err)?)
        .spawn()?;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if start.elapsed() >= Duration::from_secs(240) {
            child.kill()?;
            child.wait()?;
            bail!("{name} timed out");
        }
        thread::sleep(Duration::from_millis(20));
    };
    ensure!(
        status.code() == Some(expected),
        "{name}: {status}; see {}",
        err.display()
    );
    calls.push(json!({"name":name,"exit":expected,"seconds":start.elapsed().as_secs_f64()}));
    if expected == 0 {
        Ok(serde_json::from_reader(File::open(out)?)?)
    } else {
        Ok(serde_json::from_str(
            fs::read_to_string(err)?
                .lines()
                .last()
                .context("missing error envelope")?,
        )?)
    }
}

// Register the pinned extension ABI in this process, independently of the child.
#[allow(unsafe_code)]
fn inspect_vectors(db: &Path) -> Result<(String, usize)> {
    let code = unsafe {
        sqlite3_auto_extension(Some(transmute::<
            *const (),
            unsafe extern "C" fn(
                *mut sqlite3,
                *mut *mut c_char,
                *const sqlite3_api_routines,
            ) -> i32,
        >(sqlite_vec::sqlite3_vec_init as *const ())))
    };
    ensure!(code == SQLITE_OK, "sqlite-vec registration failed");
    let conn = Connection::open(db)?;
    let identity = conn.query_row("SELECT fingerprint FROM embedding_identity", [], |r| {
        r.get(0)
    })?;
    let mut stmt =
        conn.prepare("SELECT vec_type(embedding), embedding, sub_idx FROM vec_chunks")?;
    let mut rows = stmt.query([])?;
    let mut count = 0;
    let mut split = false;
    while let Some(row) = rows.next()? {
        let blob: Vec<u8> = row.get(1)?;
        ensure!(
            row.get::<_, String>(0)? == "int8"
                && blob.len() == 768
                && blob.iter().any(|&b| b != 0)
                && !blob.contains(&128),
            "invalid quantized embedding"
        );
        split |= row.get::<_, i64>(2)? > 0;
        count += 1;
    }
    ensure!(split, "long-document token splitting must occur");
    drop(rows);
    drop(stmt);
    let busy: i64 = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get(0))?;
    ensure!(busy == 0, "checkpoint busy");
    Ok((identity, count))
}

fn results(value: &Value) -> Result<&Vec<Value>> {
    value["data"]["results"]
        .as_array()
        .filter(|rows| !rows.is_empty())
        .context("missing search results")
}

#[test]
#[ignore = "requires a real Gemma artifact directory and a fresh verification work directory"]
fn independent_model_migration_and_rollback() -> Result<()> {
    let source = env::var_os("RECALL_TEST_BINARY")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_recall")))
        .canonicalize()?;
    let model = PathBuf::from(
        env::var_os("RECALL_GEMMA_TEST_ARTIFACT_DIR")
            .context("set RECALL_GEMMA_TEST_ARTIFACT_DIR to the model directory")?,
    )
    .canonicalize()?;
    let path = env::current_dir()?.join(
        env::var_os("RECALL_GEMMA_TEST_WORK_DIR")
            .context("set RECALL_GEMMA_TEST_WORK_DIR to a fresh work directory")?,
    );
    // All files created here (including by children) are private to the operator.
    #[allow(unsafe_code)]
    unsafe {
        libc::umask(0o077);
    }
    fs::create_dir_all(path.parent().context("work directory needs parent")?)?;
    fs::create_dir(&path)?;
    let root = path.canonicalize()?;
    let binary = root.join("recall");
    fs::copy(source, &binary)?;
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o700))?;
    fs::create_dir(root.join("logs"))?;
    fixtures::write(&root)?;
    let mut calls = Vec::new();
    let logs = root.join("logs");
    let mut invoke = |name: &str, cmd: &mut Command, expected: i32| {
        invoke(&logs, &mut calls, name, cmd, expected)
    };
    let current = root.join("current.db");
    let candidate = root.join("candidate.db");
    let old = root.join("current-manifest.json");
    let new = root.join("candidate-manifest.json");
    let select = |db: Option<&Path>, manifest: Option<&Path>| command(&root, &model, db, manifest);
    let current_cmd = || select(Some(&current), Some(&old));
    let mismatched_cmd = || select(Some(&current), Some(&new));
    let spec = invoke(
        "default-manifest",
        select(Some(&current), None).args(["model", "manifest"]),
        0,
    )?["data"]
        .clone();
    for (name, key) in [
        ("model.gguf", "model_sha256"),
        ("tokenizer.json", "tokenizer_sha256"),
    ] {
        ensure!(
            spec[key] == digest(&model.join(name))?,
            "{name}: checksum mismatch"
        );
    }
    fs::write(&old, serde_json::to_vec_pretty(&spec)?)?;
    let mut next = spec;
    next["document_prefix"] = json!("title: candidate fixture | text: ");
    fs::write(&new, serde_json::to_vec_pretty(&next)?)?;
    let first = invoke("current-index", current_cmd().args(["index"]), 0)?;
    ensure!(first["degraded"] == false, "current index degraded");
    let status = invoke("current-status", current_cmd().args(["status"]), 0)?;
    let stats = &status["data"];
    ensure!(
        stats["sessions"] == 6
            && stats["qa_chunks"] == stats["embedded"]
            && stats["embedded"].as_u64().is_some_and(|n| n > 0),
        "incomplete current index"
    );
    let (identity, windows) = inspect_vectors(&current)?;
    let query = ["search", "旧モデルへ戻す手順", "--limit", "5"];
    let before = invoke("current-search", current_cmd().args(query), 0)?;
    let hits = results(&before)?;
    ensure!(before["degraded"] == false, "current search degraded");
    let shorthand = invoke("manifest-shorthand", current_cmd().args(&query[1..]), 0)?;
    ensure!(
        shorthand["degraded"] == false && results(&shorthand)? == hits,
        "shorthand results changed"
    );
    for src in ["claude", "codex"] {
        let response = invoke(
            &format!("source-{src}"),
            current_cmd().args(["search", "索引", "--source", src]),
            0,
        )?;
        ensure!(
            response["degraded"] == false && results(&response)?.iter().all(|r| r["source"] == src),
            "source filter failed: {src}"
        );
    }
    let project = "/fixture/storage";
    let response = invoke(
        "project-filter",
        current_cmd().args(["search", "索引", "--project", project]),
        0,
    )?;
    ensure!(
        results(&response)?.iter().all(|r| r["project"]
            .as_str()
            .is_some_and(|s| s.starts_with(project))),
        "project filter failed"
    );
    let again = invoke("current-no-change", current_cmd().args(["index"]), 0)?;
    ensure!(
        again["degraded"] == false
            && again["data"]["observations"]["counts"]["inference_chunks"] == 0,
        "unchanged index inferred again"
    );
    let hash = digest(&current)?;
    let mismatch = invoke(
        "reject-update-into-old",
        mismatched_cmd().args(["index"]),
        65,
    )?;
    ensure!(
        mismatch["error"]["message"]
            .as_str()
            .is_some_and(|s| s.contains("identity mismatch"))
            && digest(&current)? == hash,
        "mismatched index write was not rejected intact"
    );
    for (name, cmd) in [
        ("mismatched-read-is-FTS-only", &["search", "manifest"][..]),
        ("mismatched-status", &["status"]),
    ] {
        let r = invoke(name, mismatched_cmd().args(cmd), 0)?;
        ensure!(
            r["degraded"] == true
                && r["notes"]
                    .as_array()
                    .context("missing notes")?
                    .iter()
                    .any(|n| n.as_str().is_some_and(|s| s.contains("identity mismatch"))),
            "{name}: missing mismatch warning"
        );
    }
    let doctor = invoke("mismatched-doctor", mismatched_cmd().args(["doctor"]), 0)?;
    ensure!(
        doctor["degraded"] == true && doctor["data"]["healthy"] == false,
        "doctor missed mismatch"
    );
    let fix = invoke(
        "mismatched-doctor-fix",
        mismatched_cmd().args(["doctor", "--fix"]),
        0,
    )?;
    ensure!(
        fix["data"]["healthy"] == false
            && fix["notes"]
                .as_array()
                .context("missing notes")?
                .iter()
                .all(|n| n
                    .as_str()
                    .is_some_and(|s| !s.contains("remove the database")))
            && digest(&current)? == hash,
        "unsafe mismatch repair"
    );
    let indexed = invoke(
        "candidate-index",
        select(Some(&candidate), Some(&new)).args(["index"]),
        0,
    )?;
    ensure!(indexed["degraded"] == false, "candidate index degraded");
    let candidate_identity: String = Connection::open(&candidate)?.query_row(
        "SELECT fingerprint FROM embedding_identity",
        [],
        |r| r.get(0),
    )?;
    ensure!(candidate_identity != identity, "identities must differ");
    for (name, spec, id) in [
        ("current-default-namespace", Some(old.as_path()), &identity),
        (
            "candidate-default-namespace",
            Some(new.as_path()),
            &candidate_identity,
        ),
    ] {
        invoke(name, select(None, spec).args(["--verbose", "status"]), 0)?;
        let path = root
            .join("default-data/recall/indexes")
            .join(id)
            .join("recall.db");
        ensure!(
            fs::read_to_string(root.join("logs").join(format!("{name}.stderr")))?
                .contains(path.to_str().context("non-UTF8 namespace")?)
                && !path.exists(),
            "incorrect read-only namespace: {name}"
        );
    }
    ensure!(digest(&current)? == hash, "candidate changed old index");
    let after = invoke("rollback-current-search", current_cmd().args(query), 0)?;
    ensure!(
        after["degraded"] == false && results(&after)? == hits && digest(&current)? == hash,
        "rollback changed results or database"
    );
    let bad = root.join("tampered-artifacts");
    fs::create_dir(&bad)?;
    fs::copy(model.join("tokenizer.json"), bad.join("tokenizer.json"))?;
    fs::write(bad.join("model.gguf"), b"wrong model identity")?;
    let fallback = invoke(
        "checksum-rejected-FTS-fallback",
        current_cmd()
            .env("RECALL_MODEL_DIR", &bad)
            .args(["search", "manifest"]),
        0,
    )?;
    ensure!(
        fallback["degraded"] == true,
        "bad checksum did not degrade search"
    );
    let healthy = invoke("live-probe-doctor", current_cmd().args(["doctor"]), 0)?;
    ensure!(
        healthy["data"]["healthy"] == true && healthy["degraded"] == false,
        "live doctor probe failed"
    );
    invoke(
        "pinned-artifacts-download-no-network",
        current_cmd().args(["model", "download"]),
        0,
    )?;
    let mut summary = json!({"status":"complete","binary_sha256":digest(&binary)?,"sessions":6,"QA_documents":stats["qa_chunks"],"windows":windows,"stored_vectors_int8_768_nonzero":true,
        "current_identity":identity,"candidate_identity":candidate_identity,"candidate_is_simulated_prefix_update":true,"default_model_namespaces_separate":true,
        "no_change_new_inference_chunks":0,"old_index_unchanged_by_candidate_and_rollback":true,"rollback_search_exactly_reproduced":true,
        "checksums_rejected_before_native_load":true,"real_CLI_doctor_probe":true,"standalone_relocated_binary_with_embedded_Metal":true,"production_index_accessed":false,"amici_used":false});
    let stdout = summary.to_string();
    summary["calls"] = json!(calls);
    fs::write(
        root.join("verification.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o600))?;
    println!("{stdout}");
    Ok(())
}
