use super::*;
use rusqlite::Connection;
use std::os::unix::fs::PermissionsExt;
use tempfile::tempdir;

// Replay a child's progress notifications against a real SQLite file. This makes
// the comparison and signal protocol testable without loading a model in CI.
#[test]
fn measures_completed_interrupted_and_legacy_runs() -> Result<()> {
    let root = tempdir()?;
    let template = root.path().join("template.db");
    let conn = Connection::open(&template)?;
    conn.execute_batch("CREATE TABLE messages(session_id TEXT, role TEXT, text TEXT);
        INSERT INTO messages VALUES ('s','user','a: b'),('s','assistant','c, d');
        CREATE TABLE qa_chunks(session_id TEXT,content TEXT,timestamp TEXT,src_rowid_lo INTEGER,src_rowid_hi INTEGER);
        INSERT INTO qa_chunks VALUES ('s','a: b, c',NULL,1,2);")?;
    drop(conn);
    let binary = root.path().join("stub");
    fs::write(
        &binary,
        r#"#!/bin/sh
set -eu
root=$(dirname "$0")
if [ ! -e "$RECALL_DB" ]; then
    cp "$root/template.db" "$RECALL_DB"
    case "$RECALL_DB" in
        */resume.db)
            echo 'index: embedding counts: {"chunks_saved":0}' >&2
            echo 'index: embedding counts: {"chunks_saved":1,"chunks_remaining_snapshot":1}' >&2
            exec sleep 10 ;;
    esac
fi
n=0
case "$RECALL_DB" in
    */bounded/*|*/legacy/*)
        if [ "$(wc -l < "$RECALL_CLAUDE_DIR/session-000000.jsonl")" -eq 6 ]; then n=1; fi ;;
esac
extra=''
case "$RECALL_DB" in
    */bounded/*) extra=',"pending_page_chunks_peak":1,"pending_body_bytes_peak":7,"pending_pages":1' ;;
esac
printf '{"degraded":false,"data":{"embedded":1,"observations":{"counts":{"inference_chunks":%s,"embeddings_reused_committed":2,"chunks_pending_snapshot":1,"chunks_remaining_snapshot":0,"chunks_saved":1%s}}}}\n' "$n" "$extra"
"#,
    )?;
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o700))?;
    for (name, flag) in [
        ("bounded", "--verify-bounded-pending"),
        ("legacy", "--all-body-baseline"),
        ("old", "--baseline"),
    ] {
        let output = root.path().join(name);
        let mut args = Args::try_parse_from([
            "measure-index",
            binary.to_str().unwrap(),
            output.to_str().unwrap(),
            "--model",
            "test",
            "--conditions",
            "fixture",
            "--sessions",
            "256",
            "--long-session-turns",
            "2",
            "--body-profile",
            "mixed",
            flag,
        ])?;
        args.verify_reuse = name == "bounded";
        benchmark(args)?;
        let reports: Vec<Value> =
            serde_json::from_reader(File::open(output.join("comparison.json"))?)?;
        let cases: Vec<_> = reports
            .iter()
            .map(|r| r["case"].as_str().unwrap())
            .collect();
        let mut expected = vec![
            "initial",
            "unchanged",
            "mtime-only",
            "append-one",
            "rebuild-final",
        ];
        if name != "old" {
            expected.extend(["interrupted", "resume"]);
        }
        assert_eq!(cases, expected);
        assert_eq!(reports[0]["stored"]["messages"], 2);
        assert_eq!(
            reports[0]["stored"]["body_sha256"],
            "cf4f667abdcddb46c360fed303d3ee60ad902e563ee73cfb88eda7eaee69fc68"
        );
        if name != "old" {
            assert_eq!(reports[5]["exit_code"], -libc::SIGTERM);
            assert_eq!(reports[5]["interruption_requested"], true);
            assert_eq!(reports[6]["data"]["embedded"], 1);
            let key = if name == "bounded" {
                "pending_body_bytes_peak"
            } else {
                "baseline_pending_body_bytes_derived"
            };
            assert_eq!(reports[6][key], 7);
        }
    }
    // An apparently healthy child can still reuse the wrong content or discard
    // a partial save. Replay each regression at the corresponding invocation.
    let altered = root.path().join("altered.db");
    fs::copy(&template, &altered)?;
    Connection::open(altered)?.execute("UPDATE messages SET text='wrong body'", [])?;
    let original = fs::read_to_string(&binary)?;
    for (stage, mutation, reason) in [
        (
            "mtime-only",
            "cp \"$root/altered.db\" \"$RECALL_DB\"",
            "mtime-only run changed",
        ),
        ("append-one", "n=0", "prefix reuse count mismatch"),
        ("unchanged", "n=1", "inferred again"),
        (
            "rebuild-final",
            "cp \"$root/altered.db\" \"$RECALL_DB\"",
            "differ from full rebuild",
        ),
        (
            "resume",
            "cp \"$root/altered.db\" \"$RECALL_DB\"",
            "resumed bodies",
        ),
        ("resume", "embedded=0", "preserved partial save"),
    ] {
        let output = root.path().join(stage).join("bounded");
        let inject = format!(
            "embedded=1\nif [ -e \"$(dirname \"$RECALL_DB\")/{stage}.stdout\" ]; then {mutation}; fi\nprintf"
        );
        let script = original
            .replace("printf", &inject)
            .replace("\"embedded\":1", "\"embedded\":%s")
            .replace("\"$n\" \"$extra\"", "\"$embedded\" \"$n\" \"$extra\"");
        fs::write(&binary, script)?;
        let args = Args::try_parse_from([
            "measure-index",
            binary.to_str().unwrap(),
            output.to_str().unwrap(),
            "--model",
            "test",
            "--conditions",
            "fixture",
            "--sessions",
            "256",
            "--long-session-turns",
            "2",
            "--verify-reuse",
        ])?;
        assert!(
            benchmark(args).unwrap_err().to_string().contains(reason),
            "{stage}: {reason}"
        );
        fs::remove_dir_all(output)?;
    }
    // Recheck reports that look successful but would invalidate a timing sample.
    let output = root.path().join("bounded");
    let mut args = Args::try_parse_from([
        "measure-index",
        binary.to_str().unwrap(),
        output.to_str().unwrap(),
        "--model",
        "test",
        "--conditions",
        "fixture",
        "--verify-bounded-pending",
    ])?;
    let db = template;
    fs::write(&binary, "#!/bin/sh\ncat \"$(dirname \"$0\")/response\"\n")?;
    let good: Value = serde_json::from_reader(File::open(output.join("initial.stdout"))?)?;
    for (key, value, reason) in [
        ("chunks_saved", json!(0), "completely embedded"),
        ("chunks_pending_snapshot", Value::Null, "missing count"),
        ("pending_page_chunks_peak", json!(1025), "bounds violated"),
    ] {
        let mut response = good.clone();
        response["data"]["observations"]["counts"][key] = value;
        record(&root.path().join("response"), &response)?;
        assert!(
            args.run("initial", &db)
                .unwrap_err()
                .to_string()
                .contains(reason)
        );
    }
    let mut response = good.clone();
    let counts = &mut response["data"]["observations"]["counts"];
    counts["chunks_pending_snapshot"] = json!(1025);
    counts["chunks_saved"] = json!(1025);
    record(&root.path().join("response"), &response)?;
    assert!(
        args.run("initial", &db)
            .unwrap_err()
            .to_string()
            .contains("multiple pages")
    );
    args.verify_bounded_pending = false;
    args.all_body_baseline = true;
    assert!(
        args.run("initial", &db)
            .unwrap_err()
            .to_string()
            .contains("pre-#326")
    );
    args.all_body_baseline = false;
    response["degraded"] = json!(true);
    record(&root.path().join("response"), &response)?;
    assert!(
        args.run("initial", &db)
            .unwrap_err()
            .to_string()
            .contains("degraded")
    );
    record(&root.path().join("response"), &good)?;
    assert!(
        args.run("interrupted", &db)
            .unwrap_err()
            .to_string()
            .contains("partial run")
    );
    fs::write(&binary, "#!/bin/sh\nexit 23\n")?;
    assert!(
        args.run("initial", &db)
            .unwrap_err()
            .to_string()
            .contains("initial failed")
    );
    fs::write(
        &binary,
        "#!/bin/sh\necho 'index: embedding counts: {' >&2\nexec sleep 10\n",
    )?;
    assert!(args.run("initial", &db).is_err());
    Ok(())
}
