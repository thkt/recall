use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Args;
use rusqlite::Connection;

use crate::commands::{
    open_or_create_db, resolve_db_path, search_degraded_note,
    try_load_embedder_cached_with_reporter,
};
use crate::db::{Compaction, compact, fix_orphan_embeddings};
use crate::embedding::Embed;
use crate::envelope::{CommandOutput, Note};
use crate::model::{self, DegradedReason, ModelHost, degrade_with_warn};
use crate::runtime::{done, home_dir, info as cli_info, warning};
use crate::{embedder, index_observer, indexer};

fn preserved_embedded_note(count: usize) -> Option<String> {
    (count > 0).then(|| {
        format!(
            "preserved embeddings for {count} session(s) the model could not rebuild this run — semantic search for them stays intact; re-run `recall index` once the model can embed again to refresh any that changed"
        )
    })
}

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
) -> Result<CommandOutput> {
    let home = home_dir().context("Could not determine home directory")?;
    let roots = indexer::SessionRoots::resolve(&home, |key| env::var_os(key));
    let opts = indexer::IndexOptions {
        force,
        claude_dir: &roots.claude,
        codex_dir: &roots.codex,
        codex_archived_dir: roots.archive.as_deref(),
    };
    let outcome = index_and_report_observed(
        db_path,
        &opts,
        || index_embedder(&model::HOST),
        embed_options_from_flags(flags.token_budget, flags.forward_pause_ms),
        &index_observer::Observer::stderr(),
    )?;
    if let Some(note) = outcome.degraded_note() {
        cli_info(note);
    }
    if let Some(note) = preserved_embedded_note(outcome.preserved_embedded) {
        cli_info(&note);
    }
    Ok(index_command_output(&outcome))
}

pub(crate) fn index_embedder(host: &ModelHost<'_>) -> Result<Arc<dyn Embed>, DegradedReason> {
    try_load_embedder_cached_with_reporter(|| host.load_probing(), |_: &str| {})
}

pub(crate) enum EmbedPass {
    Ran(embedder::EmbedResult),
    Deferred(Option<String>),
}

impl Default for EmbedPass {
    fn default() -> Self {
        Self::Ran(embedder::EmbedResult::default())
    }
}

#[derive(Default)]
pub(crate) struct IndexOutcome {
    pub(crate) embed: EmbedPass,
    pub(crate) skipped_roots: Vec<indexer::SkippedRoot>,
    pub(crate) preserved_embedded: usize,
    pub(crate) parse_diagnostics: Vec<indexer::FileParseDiagnostics>,
    pub(crate) observations: serde_json::Value,
}

impl IndexOutcome {
    pub(crate) fn degraded_note(&self) -> Option<&str> {
        match &self.embed {
            EmbedPass::Deferred(note) => note.as_deref(),
            EmbedPass::Ran(_) => None,
        }
    }
}

pub(crate) fn index_command_output(outcome: &IndexOutcome) -> CommandOutput {
    let mut notes = Vec::new();
    let (embedded, failed_count) = match &outcome.embed {
        EmbedPass::Deferred(note) => {
            notes.extend(note.clone().map(Note::shown));
            (0, 0)
        }
        EmbedPass::Ran(result) => {
            if result.failed_count > 0 {
                notes.push(Note::new(format!(
                    "{n} chunk(s) failed to embed (batch inference failed); rerun `recall index` to retry",
                    n = result.failed_count,
                )));
            }
            (result.embedded, result.failed_count)
        }
    };
    for skipped in &outcome.skipped_roots {
        notes.push(Note::shown(skipped.note()));
    }
    if let Some(note) = preserved_embedded_note(outcome.preserved_embedded) {
        notes.push(Note::shown(note));
    }
    notes.extend(
        outcome
            .parse_diagnostics
            .iter()
            .flat_map(indexer::FileParseDiagnostics::notes)
            .map(Note::shown),
    );
    let degraded = !notes.is_empty();
    let skipped_roots: Vec<_> = outcome
        .skipped_roots
        .iter()
        .map(|s| {
            serde_json::json!({
                "source": s.source.as_str(),
                "preserved_sessions": s.preserved_sessions,
                "reason": s.reason.as_str(),
            })
        })
        .collect();
    let parse_diagnostics: Vec<_> = outcome
        .parse_diagnostics
        .iter()
        .map(|diagnostic| {
            serde_json::json!({
                "file_path": diagnostic.display_path(),
                "source": diagnostic.source.as_str(),
                "invalid_json_lines": diagnostic.lines.invalid_json_lines,
                "invalid_utf8_lines": diagnostic.lines.invalid_utf8_lines,
                "incomplete_tail_lines": diagnostic.lines.incomplete_tail_lines,
                "read_error": diagnostic.read_error,
            })
        })
        .collect();
    let data = serde_json::json!({
        "observations": outcome.observations,
        "parse_diagnostics": parse_diagnostics,
        "embedded": embedded,
        "failed_count": failed_count,
        "skipped_roots": skipped_roots,
        "preserved_embedded": outcome.preserved_embedded,
    });
    CommandOutput::with_notes(String::new(), data, degraded, notes)
}

#[cfg(test)]
pub(crate) fn index_and_report_with<F>(
    db_path: &Option<PathBuf>,
    opts: &indexer::IndexOptions,
    load_embedder: F,
) -> Result<IndexOutcome>
where
    F: FnOnce() -> Result<Arc<dyn Embed>, DegradedReason>,
{
    index_and_report_observed(
        db_path,
        opts,
        load_embedder,
        embedder::EmbedOptions::default(),
        &index_observer::Observer::stderr(),
    )
}

pub(crate) fn index_and_report_observed<F>(
    db_path: &Option<PathBuf>,
    opts: &indexer::IndexOptions,
    load_embedder: F,
    embed_options: embedder::EmbedOptions,
    observer: &index_observer::Observer,
) -> Result<IndexOutcome>
where
    F: FnOnce() -> Result<Arc<dyn Embed>, DegradedReason>,
{
    let pipeline = observer.stage("total");
    let path = resolve_db_path(db_path)?;
    let opening = observer.stage("database_open");
    let mut conn = open_or_create_db(&path)?;
    opening.finish("complete");

    let load_result = load_and_probe_embedder(load_embedder, observer);
    let embed_capable = load_result.is_ok();

    let stats = indexer::index_from_dirs_observed(&mut conn, opts, embed_capable, observer)?;
    observer.count("sessions_stored", stats.total_sessions);
    report_indexed_sessions(&stats);

    let settled = indexer::settle(&mut conn, &stats, observer)?;
    for note in settled
        .parse_diagnostics
        .iter()
        .flat_map(indexer::FileParseDiagnostics::notes)
    {
        warning(&note);
    }
    if settled.chunks_created > 0 {
        done(&format!("Created {} chunks", settled.chunks_created));
    } else {
        done("Chunks up to date");
    }
    if opts.force {
        fix_orphan_embeddings(&conn)?;
    }

    let embed = match load_result {
        Ok(embedder) => EmbedPass::Ran(embedder::embed_pending_observed(
            &mut conn,
            embedder.as_ref(),
            None,
            &embed_options,
            observer,
        )?),
        Err(reason) => {
            let extraction = observer.stage("pending_extraction");
            let pending_total = embedder::pending_count(&conn)?;
            extraction.finish("complete");
            observer.start_embedding(pending_total);
            EmbedPass::Deferred(search_degraded_note(reason))
        }
    };
    if stats.bulk_run {
        compact_index(&conn, observer);
    }
    pipeline.finish("complete; see counts for deferred or failed work");
    Ok(IndexOutcome {
        embed,
        skipped_roots: stats.skipped_roots,
        preserved_embedded: stats.preserved_embedded,
        parse_diagnostics: settled.parse_diagnostics,
        observations: observer.snapshot(),
    })
}

fn compact_index(conn: &Connection, observer: &index_observer::Observer) {
    let compaction = observer.stage("compaction");
    match compact(conn) {
        Ok(Compaction::WalEmptied) => compaction.finish("complete"),
        Ok(Compaction::WalStillRead) => {
            compaction.finish("compacted; write-ahead log not emptied");
            observer.warn("compacted the index, but could not empty its write-ahead log because another connection is still reading it; searches may stay slower until the next `recall index` writes to the index");
        }
        Err(error) => {
            compaction.finish("failed; indexed data kept uncompacted");
            observer.warn(&format!(
                "could not compact the index ({}); indexed sessions and embeddings are kept, and the next `recall rebuild` or `recall index` that ingests {} or more files compacts it again",
                format!("{error:#}").replace(['\n', '\r'], " "), indexer::BULK_RUN_MIN_FILES
            ))
        }
    }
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
            .embed_document("probe")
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

fn report_indexed_sessions(stats: &indexer::IndexStats) {
    let main_msg = if stats.indexed > 0 {
        format!(
            "Indexed {} sessions in {:.1}s",
            stats.indexed, stats.elapsed_secs
        )
    } else if !stats.parse_diagnostics.is_empty() {
        format!(
            "{} sessions stored; {} file(s) with unresolved parsing diagnostics",
            stats.total_sessions,
            stats.parse_diagnostics.len()
        )
    } else {
        format!("{} sessions up to date", stats.total_sessions)
    };
    done(&main_msg);
    for skipped in &stats.skipped_roots {
        warning(&skipped.note());
    }
}

#[cfg(test)]
mod tests;
