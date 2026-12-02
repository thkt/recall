//! Run with `cargo run --example measure-search -- BINARY QUERIES [OPTIONS]`.
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde::Serialize;
use serde_json::{Value, json};

mod page_cache;

#[derive(Parser)]
#[command(
    about = "Time recall searches against an existing index. Report only timings and counts."
)]
struct Args {
    binary: PathBuf,
    /// One query per line. Blank lines and comments beginning with # are ignored.
    queries: PathBuf,
    #[arg(long)]
    db_path: Option<PathBuf>,
    #[arg(long, default_value = "3", value_parser = clap::value_parser!(u32).range(1..))]
    runs: u32,
    #[arg(long, default_value = "2.0", allow_negative_numbers = true)]
    limit_seconds: f64,
    /// Also measure after invalidating these files before each search (repeatable).
    #[arg(long, value_name = "FILE")]
    drop_from_memory: Vec<PathBuf>,
}

#[derive(Serialize)]
struct Summary {
    runs: usize,
    p50_seconds: f64,
    p95_seconds: f64,
    max_seconds: f64,
    over_limit: usize,
    failed: usize,
    degraded: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    left_in_memory_fraction: Option<f64>,
}

impl Summary {
    fn passes(&self, limit: f64) -> bool {
        self.p95_seconds <= limit && self.failed == 0
    }
}

fn measure(
    queries: &[&str],
    runs: u32,
    limit: f64,
    files: &[PathBuf],
    mut search: impl FnMut(&str) -> Result<(f64, bool, bool)>,
) -> Result<Summary> {
    search(queries[0])?; // One untimed warm-up per mode.
    let mut seconds = Vec::new();
    let (mut failed, mut degraded) = (0, 0);
    let mut remaining = 0.0_f64;
    for &query in queries {
        for _ in 0..runs {
            if !files.is_empty() {
                remaining = remaining.max(page_cache::drop_files(files)?);
            }
            let (elapsed, did_fail, was_degraded) = search(query)?;
            seconds.push(elapsed);
            failed += usize::from(did_fail);
            degraded += usize::from(was_degraded);
        }
    }
    seconds.sort_unstable_by(f64::total_cmp);
    let n = seconds.len();
    // Match Python round(0.95 * n), including ties to even.
    #[allow(clippy::cast_possible_truncation)]
    let rank = (0.95 * n as f64).round_ties_even() as usize;
    Ok(Summary {
        runs: n,
        p50_seconds: (seconds[(n - 1) / 2] + seconds[n / 2]) / 2.0,
        p95_seconds: seconds[rank.saturating_sub(1)],
        max_seconds: seconds[n - 1],
        over_limit: seconds.iter().filter(|&&s| s > limit).count(),
        failed,
        degraded,
        left_in_memory_fraction: (!files.is_empty()).then_some(remaining),
    })
}

impl Args {
    fn command(&self, empty_model: Option<&Path>) -> Command {
        let mut cmd = Command::new(&self.binary);
        if let Some(path) = &self.db_path {
            cmd.env("RECALL_DB", path);
        }
        if let Some(dir) = empty_model {
            cmd.env("RECALL_MODEL_DIR", dir);
        }
        cmd
    }

    fn run(&self, mut stdout: impl Write) -> Result<ExitCode> {
        ensure!(
            self.limit_seconds.is_finite(),
            "--limit-seconds must be finite"
        );
        let input = fs::read_to_string(&self.queries)?;
        let queries: Vec<_> = input
            .split([
                '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}',
                '\u{2029}',
            ])
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.starts_with('#'))
            .collect();
        ensure!(!queries.is_empty(), "the queries file holds no query");
        let missing: Vec<_> = self
            .drop_from_memory
            .iter()
            .filter(|p| !p.is_file())
            .map(|p| p.file_name().unwrap_or_default().to_string_lossy())
            .collect();
        ensure!(
            missing.is_empty(),
            "--drop-from-memory names no file: {}",
            missing.join(", ")
        );
        let empty = tempfile::tempdir()?;
        let status = self.command(None).args(["status", "--json"]).output()?;
        ensure!(
            status.status.success(),
            "`recall status` failed: {}",
            String::from_utf8_lossy(&status.stderr).trim()
        );
        let status: Value = serde_json::from_slice(&status.stdout)?;
        let mut index = json!({});
        for key in ["sessions", "qa_chunks", "embedded", "model_ready"] {
            index[key] = status["data"]
                .get(key)
                .with_context(|| format!("status lacks {key}"))?
                .clone();
        }
        let mut modes = json!({});
        let mut within_limit = true;
        for cold in [false, true] {
            if cold && self.drop_from_memory.is_empty() {
                break;
            }
            let files = if cold {
                self.drop_from_memory.as_slice()
            } else {
                &[]
            };
            for (name, model) in [("hybrid", None), ("keyword_only", Some(empty.path()))] {
                let summary = measure(&queries, self.runs, self.limit_seconds, files, |query| {
                    let mut cmd = self.command(model);
                    cmd.args(["search", query, "--json"]);
                    let start = Instant::now();
                    let output = cmd.output()?;
                    let elapsed = start.elapsed().as_secs_f64();
                    let failed = !output.status.success();
                    let degraded = if failed {
                        false
                    } else {
                        let response: Value = serde_json::from_slice(&output.stdout)?;
                        response
                            .as_object()
                            .context("search response must be a JSON object")?
                            .get("degraded")
                            .and_then(Value::as_bool)
                            == Some(true)
                    };
                    Ok((elapsed, failed, degraded))
                })?;
                within_limit &= summary.passes(self.limit_seconds);
                let key = if cold {
                    format!("{name}_after_drop")
                } else {
                    name.to_owned()
                };
                modes[key] = serde_json::to_value(summary)?;
            }
        }
        let report = json!({
            "index": index,
            "queries": queries.len(),
            "limit_seconds": self.limit_seconds,
            "modes": modes,
            "within_limit": within_limit,
        });
        serde_json::to_writer_pretty(&mut stdout, &report)?;
        writeln!(stdout)?;
        Ok(if within_limit {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        })
    }
}

fn main() -> ExitCode {
    match Args::parse().run(io::stdout().lock()) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests;
