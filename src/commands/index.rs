use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Args;
use rusqlite::Connection;
use serde_json::{Value, json};

use crate::commands::{open_or_create_db, resolve_db_path, search_degraded_note};
use crate::db::{Compaction, compact, fix_orphan_embeddings};
use crate::embedding::Embed;
use crate::envelope::{CommandOutput, Note};
use crate::model::{DegradedReason, ModelHost, degrade_with_warn, resident};
use crate::runtime::{done, home_dir, info as cli_info, warning};
use crate::{ansi, embedder, index_observer, indexer};

#[derive(Debug, Args)]
pub(crate) struct EmbedFlags {
    /// Forward-pass token budget override; smaller values shorten each GPU
    /// forward so the host stays responsive during large embed runs. Gemma
    /// packing is capped at 8192 tokens; one attention window remains atomic.
    #[arg(long, env = "RECALL_TOKEN_BUDGET")]
    token_budget: Option<usize>,

    /// Pause (in milliseconds) after each GPU forward pass, yielding the GPU
    /// to interactive processes; trades throughput for host responsiveness
    /// during large embed runs.
    #[arg(long, env = "RECALL_FORWARD_PAUSE_MS")]
    forward_pause_ms: Option<u64>,
}

fn embed_options_from_flags(
    token_budget: Option<usize>,
    forward_pause_ms: Option<u64>,
) -> embedder::EmbedOptions {
    embedder::EmbedOptions {
        token_budget,
        forward_pause: forward_pause_ms.map(Duration::from_millis),
    }
}

pub(crate) fn index_and_report(
    db_path: &Option<PathBuf>,
    force: bool,
    flags: &EmbedFlags,
    host: &ModelHost<'_>,
) -> Result<CommandOutput> {
    let home = home_dir().context("Could not determine home directory")?;
    let roots = indexer::SessionRoots::resolve(&home, |key| env::var_os(key));
    let opts = indexer::IndexOptions {
        force,
        claude_dir: &roots.claude,
        codex_dir: &roots.codex,
        codex_archived_dir: roots.archive.as_deref(),
    };
    index_and_report_observed(
        db_path,
        &opts,
        || {
            if !force && let Some(model) = resident::connect() {
                return Ok(model);
            }
            index_embedder(host)
        },
        embed_options_from_flags(flags.token_budget, flags.forward_pause_ms),
        index_observer::Observer::stderr(),
    )
}

pub(crate) fn index_embedder(host: &ModelHost<'_>) -> Result<Arc<dyn Embed>, DegradedReason> {
    host.load_cached()
        .inspect_err(DegradedReason::log_load_failure)
}

#[derive(Default)]
struct IndexWarnings {
    rows: Vec<Value>,
    notes: Vec<Note>,
}

impl IndexWarnings {
    fn warn(&mut self, text: String) {
        warning(&text);
        self.notes.push(Note::shown(text));
    }
}

fn report_parse_diagnostics(diagnostics: &[indexer::FileParseDiagnostics]) -> IndexWarnings {
    let mut report = IndexWarnings::default();
    for diagnostic in diagnostics {
        let lines = diagnostic.lines;
        let path: String = ansi::strip_control_chars(&diagnostic.file_path.to_string_lossy())
            .chars()
            .filter(|c| !c.is_control())
            .take(240)
            .collect();
        if lines.invalid_json_lines + lines.invalid_utf8_lines > 0 {
            report.warn(format!(
                "{path}: skipped {} invalid JSON line(s) and {} invalid UTF-8 line(s); repair the source file, then rerun `recall index` (use `recall rebuild` if size and mtime are unchanged)",
                lines.invalid_json_lines, lines.invalid_utf8_lines,
            ));
        }
        if lines.incomplete_tail_lines > 0 {
            report.warn(format!(
                "{path}: {} incomplete final line(s), possibly still being written; wait for the next append, then rerun `recall index`; if the writer has stopped, repair the source file",
                lines.incomplete_tail_lines,
            ));
        }
        if diagnostic.read_error {
            report.warn(format!(
                "{path}: 1 file could not be read; check file access and UTF-8 path encoding, then rerun `recall index`; existing indexed data was retained",
            ));
        }
        report.rows.push(json!({
            "file_path": path,
            "source": diagnostic.source.as_str(),
            "invalid_json_lines": lines.invalid_json_lines,
            "invalid_utf8_lines": lines.invalid_utf8_lines,
            "incomplete_tail_lines": lines.incomplete_tail_lines,
            "read_error": diagnostic.read_error,
        }));
    }
    report
}

fn index_output(
    embed: Result<embedder::EmbedResult, DegradedReason>,
    skipped_roots: IndexWarnings,
    preserved_embedded: usize,
    diagnostics: IndexWarnings,
    observations: Value,
) -> CommandOutput {
    let mut notes = Vec::new();
    let (embedded, failed_count) = match embed {
        Err(reason) => {
            if let Some(note) = search_degraded_note(reason) {
                cli_info(&note);
                notes.push(Note::shown(note));
            }
            (0, 0)
        }
        Ok(result) => {
            if result.failed_count > 0 {
                notes.push(Note::new(format!(
                    "{n} chunk(s) failed to embed (batch inference failed); rerun `recall index` to retry",
                    n = result.failed_count,
                )));
            }
            (result.embedded, result.failed_count)
        }
    };
    notes.extend(skipped_roots.notes);
    if preserved_embedded > 0 {
        let note = format!(
            "preserved embeddings for {preserved_embedded} session(s) the model could not rebuild this run — semantic search for them stays intact; re-run `recall index` once the model can embed again to refresh any that changed"
        );
        cli_info(&note);
        notes.push(Note::shown(note));
    }
    notes.extend(diagnostics.notes);
    let degraded = !notes.is_empty();
    let mut data = json!({
        "embedded": embedded,
        "failed_count": failed_count,
        "preserved_embedded": preserved_embedded,
    });
    data["skipped_roots"] = Value::Array(skipped_roots.rows);
    data["parse_diagnostics"] = Value::Array(diagnostics.rows);
    data["observations"] = observations;
    CommandOutput::with_notes(String::new(), data, degraded, notes)
}

#[cfg(test)]
pub(crate) fn index_and_report_with<F>(
    db_path: &Option<PathBuf>,
    opts: &indexer::IndexOptions,
    load_embedder: F,
) -> Result<CommandOutput>
where
    F: FnOnce() -> Result<Arc<dyn Embed>, DegradedReason>,
{
    index_and_report_observed(
        db_path,
        opts,
        load_embedder,
        embedder::EmbedOptions::default(),
        index_observer::Observer::stderr(),
    )
}

pub(crate) fn index_and_report_observed<F>(
    db_path: &Option<PathBuf>,
    opts: &indexer::IndexOptions,
    load_embedder: F,
    embed_options: embedder::EmbedOptions,
    observer: index_observer::Observer,
) -> Result<CommandOutput>
where
    F: FnOnce() -> Result<Arc<dyn Embed>, DegradedReason>,
{
    let pipeline = observer.stage("total");
    let path = resolve_db_path(db_path)?;
    let opening = observer.stage("database_open");
    let mut conn = open_or_create_db(&path)?;
    opening.finish("complete");

    let load_result = load_and_probe_embedder(load_embedder, &observer);
    let embed_capable = load_result.is_ok();

    let stats = indexer::index_from_dirs_observed(&mut conn, opts, embed_capable, &observer)?;
    observer.count("sessions_stored", stats.total_sessions);
    let skipped_roots = report_indexed_sessions(&stats);

    let (bulk_run, preserved_embedded) = (stats.bulk_run, stats.preserved_embedded);
    let settled = indexer::settle(&mut conn, stats, &observer)?;
    let diagnostics = report_parse_diagnostics(&settled.parse_diagnostics);
    if settled.chunks_created > 0 {
        done(&format!("Created {} chunks", settled.chunks_created));
    } else {
        done("Chunks up to date");
    }
    if opts.force {
        fix_orphan_embeddings(&conn)?;
    }

    let embed = match load_result {
        Ok(embedder) => Ok(embedder::embed_pending_observed(
            &mut conn,
            embedder.as_ref(),
            None,
            &embed_options,
            &observer,
        )?),
        Err(reason) => {
            let extraction = observer.stage("pending_extraction");
            let pending_total = embedder::pending_count(&conn)?;
            extraction.finish("complete");
            observer.start_embedding(pending_total);
            Err(reason)
        }
    };
    if bulk_run {
        compact_index(&conn, &observer);
    }
    pipeline.finish("complete; see counts for deferred or failed work");
    drop(conn);
    let observations = observer.snapshot();
    drop(observer); // Emit the final progress line before the model and preservation notes.
    Ok(index_output(
        embed,
        skipped_roots,
        preserved_embedded,
        diagnostics,
        observations,
    ))
}

fn compact_index(conn: &Connection, observer: &index_observer::Observer) {
    let compaction = observer.stage("compaction");
    let warning = match compact(conn) {
        Ok(Compaction::WalEmptied) => return compaction.finish("complete"),
        Ok(Compaction::WalStillRead) => {
            compaction.finish("compacted; write-ahead log not emptied");
            "compacted the index, but could not empty its write-ahead log because another connection is still reading it; searches may stay slower until the next `recall index` writes to the index"
        }
        Err(error) => {
            compaction.finish("failed; indexed data kept uncompacted");
            &format!(
                "could not compact the index ({}); indexed sessions and embeddings are kept, and the next `recall rebuild` or `recall index` that ingests {} or more files compacts it again",
                format!("{error:#}").replace(['\n', '\r'], " "),
                indexer::BULK_RUN_MIN_FILES
            )
        }
    };
    observer.warn(warning);
}

fn load_and_probe_embedder<F>(
    load_embedder: F,
    observer: &index_observer::Observer,
) -> Result<Arc<dyn Embed>, DegradedReason>
where
    F: FnOnce() -> Result<Arc<dyn Embed>, DegradedReason>,
{
    let loading = observer.stage("model_load_probe");
    let load_result = load_embedder().and_then(|embedder| {
        embedder
            .probe_document()
            .map(|_| embedder)
            .map_err(degrade_with_warn(
                "embedder inference probe: embed_document",
                DegradedReason::ProbeFailed,
            ))
    });
    loading.finish(if load_result.is_ok() {
        "ready"
    } else {
        "unavailable; embedding deferred"
    });
    load_result
}

fn report_indexed_sessions(stats: &indexer::IndexStats) -> IndexWarnings {
    let main_msg = if stats.indexed > 0 {
        format!(
            "Indexed {} sessions in {:.1}s",
            stats.indexed, stats.elapsed_secs
        )
    } else if stats.unresolved_files > 0 {
        format!(
            "{} sessions stored; {} file(s) with unresolved parsing diagnostics",
            stats.total_sessions, stats.unresolved_files
        )
    } else {
        format!("{} sessions up to date", stats.total_sessions)
    };
    done(&main_msg);
    let mut report = IndexWarnings::default();
    for root in &stats.skipped_roots {
        report.warn(root.note());
        report.rows.push(json!({
            "source": root.source.as_str(),
            "preserved_sessions": root.preserved_sessions,
            "reason": root.reason.as_str(),
        }));
    }
    report
}

#[cfg(test)]
mod tests;
