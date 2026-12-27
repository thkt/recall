use super::*;
use rusqlite::Connection;
use std::os::unix::fs::PermissionsExt;
use tempfile::tempdir;

#[test]
fn measures_completed_interrupted_and_resumed_runs() -> Result<()> {
    let root = tempdir()?;
    let template = root.path().join("template.db");
    let conn = Connection::open(&template)?;
    conn.execute_batch("CREATE TABLE messages(session_id TEXT, role TEXT, text TEXT);
        INSERT INTO messages VALUES ('s','user','a: b'),('s','assistant','c, d');
        CREATE TABLE qa_chunks(session_id TEXT,content TEXT,timestamp TEXT,src_rowid_lo INTEGER,src_rowid_hi INTEGER);
        INSERT INTO qa_chunks VALUES ('s','a: b, c',NULL,1,2);")?;
    let snapshot = stored::snapshot(&conn)?;
    assert_eq!(snapshot["messages"], 2);
    assert_eq!(
        snapshot["body_sha256"],
        "cf4f667abdcddb46c360fed303d3ee60ad902e563ee73cfb88eda7eaee69fc68"
    );
    let db = root.path().join("single.db");
    fs::copy(&template, &db)?;
    conn.execute_batch(
        "INSERT INTO messages VALUES
        ('session-000000','user','q'),('session-000000','assistant','a'),
        ('session-000000','user','q2'),('session-000000','assistant','a2'),
        ('session-000000','user','q3'),('session-000000','assistant','a3');
        INSERT INTO qa_chunks VALUES
        ('session-000000','first',NULL,3,4),
        ('session-000000','second',NULL,5,6),
        ('session-000000','third',NULL,5,6),
        ('session-000000','fourth',NULL,7,8);",
    )?;
    drop(conn);
    let appended = root.path().join("appended.db");
    fs::copy(&template, &appended)?;
    Connection::open(&appended)?.execute_batch(
        "INSERT INTO messages VALUES
        ('session-000000','user','q4'),('session-000000','assistant','a4');
        INSERT INTO qa_chunks VALUES
        ('session-000000','fifth',NULL,9,10),
        ('session-000000','sixth',NULL,9,10);",
    )?;
    let binary = root.path().join("stub");
    fs::write(
        &binary,
        r#"#!/bin/sh
set -eu
root=$(dirname "$0")
test "${2:-}" = "--verbose" || exit 9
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
if [ "$(wc -l < "$RECALL_CLAUDE_DIR/session-000000.jsonl")" -eq 8 ]; then
    n=2
    cp "$root/appended.db" "$RECALL_DB"
fi
reuse=4
embedded=1
if [ -f "$root/fault" ]; then . "$root/fault"; fi
printf '{"degraded":false,"data":{"embedded":%s,"observations":{"counts":{"inference_chunks":%s,"embeddings_reused_committed":%s,"chunks_pending_snapshot":1,"chunks_remaining_snapshot":0,"chunks_saved":1,"pending_page_chunks_peak":1,"pending_body_bytes_peak":7,"pending_pages":1}}}}\n' "$embedded" "$n" "$reuse"
"#,
    )?;
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o700))?;
    let arguments = |output: &Path, flags: &[&str]| {
        let required = [
            "--model",
            "test",
            "--conditions",
            "fixture",
            "--sessions",
            "257",
            "--long-session-turns",
            "3",
        ];
        let argv = [Path::new("measure-index"), &binary, output]
            .into_iter()
            .chain(required.iter().chain(flags).map(Path::new));
        Args::try_parse_from(argv)
    };
    let output = root.path().join("bounded");
    benchmark(arguments(
        &output,
        &[
            "--body-profile",
            "mixed",
            "--verify-bounded-pending",
            "--verify-reuse",
        ],
    )?)?;
    let reports: Vec<Value> = serde_json::from_reader(File::open(output.join("comparison.json"))?)?;
    let cases: Vec<_> = reports
        .iter()
        .map(|r| r["case"].as_str().unwrap())
        .collect();
    assert_eq!(
        cases,
        [
            "initial",
            "unchanged",
            "mtime-only",
            "append-one",
            "rebuild-final",
            "interrupted",
            "resume"
        ]
    );
    assert_eq!(reports[5]["exit_code"], -libc::SIGTERM);
    assert_eq!(reports[5]["interruption_requested"], true);
    assert_eq!(reports[6]["data"]["embedded"], 1);
    assert_eq!(reports[6]["pending_body_bytes_peak"], 7);
    let partial = root.path().join("partial.db");
    fs::copy(&template, &partial)?;
    Connection::open(partial)?.execute("DELETE FROM qa_chunks WHERE src_rowid_lo >= 5", [])?;
    let altered = root.path().join("altered.db");
    fs::copy(&template, &altered)?;
    Connection::open(altered)?.execute("UPDATE messages SET text='wrong body'", [])?;
    let replace_db = r#"cp "$root/altered.db" "$RECALL_DB""#;
    for (i, (stage, mutation, reason)) in [
        ("mtime-only", replace_db, "mtime-only run changed"),
        (
            "initial",
            r#"cp "$root/single.db" "$RECALL_DB""#,
            "expected existing and appended chunks",
        ),
        (
            "initial",
            r#"cp "$root/partial.db" "$RECALL_DB""#,
            "expected existing and appended chunks",
        ),
        (
            "append-one",
            r#"cp "$root/template.db" "$RECALL_DB"; n=0"#,
            "expected existing and appended chunks",
        ),
        ("append-one", "reuse=3", "prefix reuse count mismatch"),
        ("append-one", "n=1", "prefix reuse count mismatch"),
        ("unchanged", "n=1", "inferred again"),
        ("rebuild-final", replace_db, "differ from full rebuild"),
        ("resume", replace_db, "resumed bodies"),
        ("resume", "embedded=0", "preserved partial save"),
        ("resume", "embedded=2", "preserved partial save"),
    ]
    .into_iter()
    .enumerate()
    {
        let output = root.path().join(format!("{stage}-{i}"));
        fs::write(
            root.path().join("fault"),
            format!(
                "if [ -e \"$(dirname \"$RECALL_DB\")/{stage}.stdout\" ]; then {mutation}; : > \"$root/fault\"; fi\n"
            ),
        )?;
        let args = arguments(&output, &["--body-profile", "mixed", "--verify-reuse"])?;
        assert!(
            benchmark(args).unwrap_err().to_string().contains(reason),
            "{stage}: {reason}"
        );
    }
    let mut args = arguments(&output, &["--verify-bounded-pending"])?;
    fs::write(&binary, "#!/bin/sh\ncat \"$(dirname \"$0\")/response\"\n")?;
    let good: Value = serde_json::from_reader(File::open(output.join("initial.stdout"))?)?;
    record(&root.path().join("response"), &good)?;
    Connection::open(&db)?.execute("INSERT INTO qa_chunks VALUES ('s','日本語',NULL,1,2)", [])?;
    let report = args.run("resume", &db)?;
    assert_eq!(report["corpus_body_bytes"], 16);
    assert_eq!(report["largest_chunk_bytes"], 9);
    let rejects = |args: &Args, stage: &str, reason: &str| {
        let err = args.run(stage, &db).unwrap_err();
        assert!(
            err.to_string().contains(reason),
            "{stage}: expected {reason}, got {err}"
        );
    };
    for (key, value, reason) in [
        ("chunks_saved", json!(0), "completely embedded"),
        ("chunks_pending_snapshot", Value::Null, "missing count"),
        ("pending_page_chunks_peak", json!(1025), "bounds violated"),
    ] {
        let mut response = good.clone();
        response["data"]["observations"]["counts"][key] = value;
        record(&root.path().join("response"), &response)?;
        rejects(&args, "initial", reason);
    }
    let mut response = good.clone();
    let counts = &mut response["data"]["observations"]["counts"];
    counts["chunks_pending_snapshot"] = json!(1025);
    counts["chunks_saved"] = json!(1025);
    record(&root.path().join("response"), &response)?;
    rejects(&args, "initial", "multiple pages");
    args.verify_bounded_pending = false;
    response["degraded"] = json!(true);
    record(&root.path().join("response"), &response)?;
    rejects(&args, "initial", "degraded");
    record(&root.path().join("response"), &good)?;
    rejects(&args, "interrupted", "partial run");
    fs::write(&binary, "#!/bin/sh\nexit 23\n")?;
    rejects(&args, "initial", "initial failed");
    fs::write(
        &binary,
        "#!/bin/sh\necho 'index: embedding counts: {' >&2\nexec sleep 10\n",
    )?;
    assert!(args.run("initial", &db).is_err());
    let conn = Connection::open(db)?;
    conn.execute("UPDATE messages SET session_id='other' WHERE rowid=2", [])?;
    assert_eq!(
        stored::snapshot(&conn).unwrap_err().to_string(),
        "chunk endpoint missing from session"
    );
    Ok(())
}
