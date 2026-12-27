use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use rusqlite::{Connection, OpenFlags};
use serde::Serialize;
use serde_json::{Value, json};
use std::env::current_dir;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;
#[path = "../../src/model/digest.rs"]
mod digest;
use digest::{hash_file, sha256_hex};
mod process;
mod stored;

#[derive(Copy, Clone, ValueEnum)]
enum Profile {
    Short,
    Mixed,
    Long,
}

#[derive(Parser)]
#[command(about = "Measure indexing on synthetic session logs with an explicit recall binary.")]
struct Args {
    binary: PathBuf,
    output: PathBuf,
    #[arg(long,default_value_t=512,value_parser=clap::value_parser!(u32).range(256..))]
    sessions: u32,
    #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u32).range(1..))]
    long_session_turns: u32,
    #[arg(long, default_value = "short", value_enum)]
    body_profile: Profile,
    #[arg(long)]
    verify_reuse: bool,
    #[arg(long)]
    verify_bounded_pending: bool,
    /// Model ID, revision and artifact identity.
    #[arg(long)]
    model: String,
    /// Hardware, OS, toolchain, cache state, settings and commit.
    #[arg(long)]
    conditions: String,
}

fn turn(out: &mut File, number: u64, profile: Profile) -> Result<()> {
    let long =
        matches!(profile, Profile::Long) || matches!(profile, Profile::Mixed) && number % 2 == 1;
    for role in ["user", "assistant"] {
        let content = format!("Synthetic {role} turn {number}: indexing measurement only.")
            .repeat(if long { 64 } else { 1 });
        writeln!(
            out,
            r#"{{"type": "{role}", "message": {{"role": "{role}", "content": "{content}"}}}}"#
        )?;
    }
    Ok(())
}

fn record(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut file = File::create(path)?;
    serde_json::to_writer_pretty(&mut file, value)?;
    writeln!(file)?;
    Ok(())
}

impl Args {
    fn run(&self, name: &str, db: &Path) -> Result<Value> {
        let interrupt = name == "interrupted";
        let mut cmd = Command::new(&self.binary);
        let action = if name == "rebuild-final" {
            "rebuild"
        } else {
            "index"
        };
        cmd.args([action, "--verbose"])
            .env("RECALL_DB", db)
            .env("RECALL_CLAUDE_DIR", self.output.join("synthetic-claude"))
            .env("RECALL_CODEX_DIR", self.output.join("absent-codex"))
            .env("RECALL_CODEX_ARCHIVED_DIR", "");
        let mut report = process::observe(&mut cmd, &self.output, name, interrupt)?;
        if report["exit_code"] == 0 {
            let mut envelope: Value =
                serde_json::from_reader(File::open(self.output.join(format!("{name}.stdout")))?)?;
            let data = envelope
                .get_mut("data")
                .context("missing index data")?
                .take();
            report["degraded"] = envelope["degraded"]
                .as_bool()
                .context("missing degraded flag")?
                .into();
            let conn = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
            report["stored"] = stored::snapshot(&conn)?;
            if matches!(name, "initial" | "rebuild-final" | "resume") && self.verify_bounded_pending
            {
                let counts = &data["observations"]["counts"];
                let count = |key: &str| {
                    counts[key]
                        .as_u64()
                        .with_context(|| format!("missing count {key}"))
                };
                let pending = count("chunks_pending_snapshot")?;
                ensure!(
                    pending > 0
                        && count("chunks_remaining_snapshot")? == 0
                        && count("chunks_saved")? == pending,
                    "measurement requires a nonempty, completely embedded snapshot"
                );
                let (total, largest): (i64, i64) = conn.query_row(
                    "SELECT sum(bytes), max(bytes) FROM (SELECT length(CAST(content AS BLOB)) AS bytes FROM qa_chunks) HAVING count(*) > 0",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                ).context("empty corpus or unreadable chunk lengths")?;
                report["corpus_body_bytes"] = json!(total);
                report["largest_chunk_bytes"] = json!(largest);
                let peak = count("pending_body_bytes_peak")?;
                ensure!(
                    (1..=u64::try_from(largest)?.max(8 * 1024 * 1024)).contains(&peak)
                        && (1..=1024).contains(&count("pending_page_chunks_peak")?),
                    "pending body/page bounds violated"
                );
                ensure!(
                    pending <= 1024 || count("pending_pages")? >= 2,
                    "multiple pages were not exercised"
                );
                report["pending_body_bytes_peak"] = json!(peak);
            }
            report["data"] = data;
        }
        record(&self.output.join(format!("{name}.json")), &report)?;
        ensure!(
            report["degraded"] != true,
            "model or indexing degraded; this is not a valid real-model timing sample"
        );
        if interrupt {
            ensure!(
                report["interruption_requested"] == true && report["exit_code"] != 0,
                "interruption did not stop a partial run; increase session count and repeat in a new output directory"
            );
        } else {
            ensure!(
                report["exit_code"] == 0,
                "{name} failed; inspect retained synthetic stderr"
            );
        }
        Ok(report)
    }
}

fn main() -> Result<()> {
    benchmark(Args::parse())
}

fn benchmark(mut args: Args) -> Result<()> {
    args.binary = args.binary.canonicalize()?;
    let output = current_dir()?.join(&args.output);
    fs::create_dir_all(output.parent().context("output requires a parent")?)?;
    fs::create_dir(output)?;
    args.output = args.output.canonicalize()?;
    let source = args.output.join("synthetic-claude");
    fs::create_dir(&source)?;
    for i in 0..args.sessions {
        let mut file = File::create(source.join(format!("session-{i:06}.jsonl")))?;
        turn(&mut file, i.into(), args.body_profile)?;
        if i == 0 {
            for j in 0..args.long_session_turns - 1 {
                turn(
                    &mut file,
                    u64::from(args.sessions) + u64::from(j),
                    args.body_profile,
                )?;
            }
        }
    }
    let hash = hash_file(&args.binary)?;
    let uname = |flag: &str| -> Result<String> {
        let result = Command::new("uname").arg(flag).output()?;
        ensure!(result.status.success(), "uname {flag} failed");
        Ok(String::from_utf8(result.stdout)?.trim().to_owned())
    };
    let script = concat!(
        include_str!("main.rs"),
        include_str!("stored.rs"),
        include_str!("process.rs"),
        include_str!("../../src/model/digest.rs"),
    );
    record(
        &args.output.join("conditions.json"),
        &json!({
        "binary_sha256":hash,"script_sha256":sha256_hex(script),
        "platform":uname("-srm")?,"machine":uname("-m")?,"model":args.model,"conditions":args.conditions,
        "sessions":args.sessions,"data":"synthetic Q&A pairs; one pair appended to the first file",
        "long_session_turns":args.long_session_turns,"body_profile":args.body_profile.to_possible_value().unwrap().get_name(),
        "pending_mode":args.verify_bounded_pending.then_some("bounded"),
        "append_pairs":1,"cache":"each invocation is a new process; filesystem/model-cache state is operator-supplied"}),
    )?;
    let db = args.output.join("index.db");
    let mut results = vec![args.run("initial", &db)?, args.run("unchanged", &db)?];
    let first = source.join("session-000000.jsonl");
    if args.long_session_turns > 1 {
        let file = File::open(&first)?;
        file.set_modified(file.metadata()?.modified()? + Duration::from_secs(2))?;
        let mtime = args.run("mtime-only", &db)?;
        ensure!(
            mtime["stored"]["body_sha256"] == results[0]["stored"]["body_sha256"],
            "mtime-only run changed stored bodies or source links"
        );
        results.push(mtime);
    }
    let first_session_chunks = || -> Result<i64> {
        let conn = Connection::open_with_flags(&db, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        Ok(conn.query_row(
            "SELECT count(*) FROM qa_chunks WHERE session_id = 'session-000000'",
            [],
            |row| row.get(0),
        )?)
    };
    let prefix = args.verify_reuse.then(first_session_chunks).transpose()?;
    turn(
        &mut OpenOptions::new().append(true).open(first)?,
        u64::from(args.sessions) + u64::from(args.long_session_turns) - 1,
        args.body_profile,
    )?;
    let appended = args.run("append-one", &db)?;
    if let Some(prefix) = prefix {
        let total = first_session_chunks()?;
        ensure!(
            prefix >= i64::from(args.long_session_turns) && total > prefix,
            "expected existing and appended chunks in the first session"
        );
        let counts = &appended["data"]["observations"]["counts"];
        ensure!(
            counts["inference_chunks"] == total - prefix
                && counts["embeddings_reused_committed"] == prefix,
            "append inference or prefix reuse count mismatch"
        );
        for result in &results[1..] {
            ensure!(
                result["data"]["observations"]["counts"]["inference_chunks"] == 0,
                "unchanged content was inferred again"
            );
        }
    }
    let final_hash = appended["stored"]["body_sha256"].clone();
    results.push(appended);
    if args.long_session_turns > 1 || args.verify_bounded_pending {
        let rebuilt = args.run("rebuild-final", &db)?;
        ensure!(
            rebuilt["stored"]["body_sha256"] == final_hash,
            "incremental stored bodies or source links differ from full rebuild"
        );
        results.push(rebuilt);
    }
    let db = args.output.join("resume.db");
    let interrupted = args.run("interrupted", &db)?;
    let resumed = args.run("resume", &db)?;
    ensure!(
        resumed["stored"]["body_sha256"] == final_hash,
        "resumed bodies or source links differ from uninterrupted indexing"
    );
    let embedded = resumed["data"]["embedded"]
        .as_u64()
        .context("missing resumed embedded count")?;
    let remaining = interrupted["last_reported_counts"]["chunks_remaining_snapshot"]
        .as_u64()
        .context("missing interrupted remaining count")?;
    ensure!(
        embedded > 0 && embedded <= remaining,
        "resume did not demonstrate a preserved partial save; repeat with a larger corpus"
    );
    results.extend([interrupted, resumed]);
    record(&args.output.join("comparison.json"), &results)
}

#[cfg(test)]
mod tests;
