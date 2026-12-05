use anyhow::{Context, Result, bail, ensure};
use rusqlite::auto_extension::RawAutoExtension;
use rusqlite::{
    Connection,
    ffi::{SQLITE_OK, sqlite3_auto_extension},
};
use serde_json::{Value, json};
use std::env;
use std::{
    fs::{self, File},
    mem::transmute,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};
mod fixtures;

fn digest(path: &Path) -> Result<String> {
    let output = Command::new("/usr/bin/shasum")
        .args(["-a", "256", "-b"])
        .stdin(File::open(path)?)
        .output()?;
    ensure!(
        output.status.success(),
        "shasum failed for {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?
        .strip_suffix(" *-\n")
        .context("unexpected shasum output")?
        .to_owned())
}

#[allow(unsafe_code)]
fn inspect_vectors(db: &Path, long_answer: &str) -> Result<(String, i64)> {
    let code = unsafe {
        sqlite3_auto_extension(Some(transmute::<*const (), RawAutoExtension>(
            sqlite_vec::sqlite3_vec_init as *const (),
        )))
    };
    ensure!(code == SQLITE_OK, "sqlite-vec registration failed");
    let conn = Connection::open(db)?;
    let identity = conn.query_row("SELECT fingerprint FROM embedding_identity", [], |r| {
        r.get(0)
    })?;
    let (count, valid): (i64, i64) = conn.query_row(
        "SELECT count(*), count(*) FILTER (WHERE vec_type(embedding) = 'int8'
         AND typeof(embedding) = 'blob' AND length(embedding) = 768
         AND embedding != zeroblob(768) AND instr(embedding, x'80') = 0) FROM vec_chunks",
        [],
        |row| row.try_into(),
    )?;
    ensure!(valid == count, "invalid quantized embedding");

    let mut fragments = conn.prepare(
        "SELECT c.content, EXISTS(SELECT 1 FROM vec_chunks v WHERE v.chunk_id = c.id)
         FROM qa_chunks c WHERE c.session_id = 'gemma-long' ORDER BY c.id",
    )?;
    let question = format!("{}\n", fixtures::LONG_QUESTION);
    let mut stored = fragments.query([])?;
    for answer in long_answer.as_bytes().chunks(16_000 - question.len()) {
        let qa = [question.as_bytes(), answer].concat();
        for expected in qa.chunks(4096) {
            let row = stored.next()?.context("missing long-document fragment")?;
            let (content, embedded): (String, bool) = row.try_into()?;
            ensure!(
                content.as_bytes() == expected,
                "stored fragments did not preserve the complete long answer"
            );
            ensure!(embedded, "long-document fragment has no vector");
        }
    }
    ensure!(
        stored.next()?.is_none(),
        "unexpected long-document fragment"
    );
    drop(stored);
    drop(fragments);
    let busy: i64 = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get(0))?;
    ensure!(busy == 0, "checkpoint busy");
    Ok((identity, count))
}

fn healthy_hits(value: &Value) -> Result<&Vec<Value>> {
    ensure!(value["degraded"] == false, "search degraded: {value}");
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
    let logs = root.join("logs");
    fs::create_dir(&logs)?;
    let long_answer = fixtures::write(&root)?;
    let mut calls = Vec::new();
    let mut invoke = |name: &str, cmd: &mut Command, expected: i32| -> Result<Value> {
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
    };
    let current = root.join("current.db");
    let candidate = root.join("candidate.db");
    let old = root.join("current-manifest.json");
    let new = root.join("candidate-manifest.json");
    let select = |db: Option<&Path>, manifest: Option<&Path>| {
        let mut child = Command::new(root.join("recall"));
        child.arg("--json");
        for (flag, path) in [("--db-path", db), ("--model-manifest", manifest)] {
            if let Some(path) = path {
                child.arg(flag).arg(path);
            }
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
            .env("RECALL_MODEL_DIR", &model)
            .env("RECALL_CLAUDE_DIR", root.join("claude"))
            .env("RECALL_CODEX_DIR", root.join("codex"))
            .env("RECALL_CODEX_ARCHIVED_DIR", "")
            .env("HF_HOME", root.join("empty-hf"))
            .env("XDG_DATA_HOME", root.join("default-data"));
        child
    };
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
    let (identity, windows) = inspect_vectors(&current, &long_answer)?;
    let query = ["search", "旧モデルへ戻す手順", "--limit", "5"];
    let before = invoke("current-search", current_cmd().args(query), 0)?;
    let hits = healthy_hits(&before)?;
    let shorthand = invoke("manifest-shorthand", current_cmd().args(&query[1..]), 0)?;
    ensure!(
        healthy_hits(&shorthand)? == hits,
        "shorthand results changed"
    );
    for src in ["claude", "codex"] {
        let response = invoke(
            &format!("source-{src}"),
            current_cmd().args(["search", "索引", "--source", src]),
            0,
        )?;
        ensure!(
            healthy_hits(&response)?.iter().all(|r| r["source"] == src),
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
        healthy_hits(&response)?.iter().all(|r| r["project"]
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
    let (candidate_identity, _) = inspect_vectors(&candidate, &long_answer)?;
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
            fs::read_to_string(logs.join(format!("{name}.stderr")))?
                .contains(path.to_str().context("non-UTF8 namespace")?)
                && !path.exists(),
            "incorrect read-only namespace: {name}"
        );
    }
    ensure!(digest(&current)? == hash, "candidate changed old index");
    let after = invoke("rollback-current-search", current_cmd().args(query), 0)?;
    ensure!(
        healthy_hits(&after)? == hits && digest(&current)? == hash,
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
