use std::path::PathBuf;
use std::time::Instant;
use std::{env, panic, thread};

use anyhow::{Context, Result};
use rusqlite::Connection;
use serde_json::{Value, json};

use crate::commands::{open_or_create_db, resolve_db_path};
use crate::db::{compact_and_checkpoint, fix_orphan_embeddings};
use crate::envelope::CommandOutput;
use crate::error::collect_warnings;
use crate::model::{DegradedReason, EmbedderLoad, ModelHost, probe_failure};
use crate::runtime::home_dir;
use crate::{ansi, embedder, index_observer, indexer};

pub(crate) fn index_and_report(
    db_path: &Option<PathBuf>,
    force: bool,
    host: &ModelHost<'_>,
    detailed: bool,
) -> Result<CommandOutput> {
    let home = home_dir().context("Could not determine home directory")?;
    let opts = indexer::IndexOptions::resolve(&home, force, |key| env::var_os(key));
    index_and_report_observed(
        db_path,
        &opts,
        || host.load_cached(),
        if detailed {
            index_observer::Observer::stderr()
        } else {
            index_observer::Observer::human()
        },
    )
}

fn report_parse_diagnostics(
    diagnostics: &[indexer::FileParseDiagnostics],
    notes: &mut Vec<String>,
) -> Vec<Value> {
    let mut rows = Vec::with_capacity(diagnostics.len());
    for diagnostic in diagnostics {
        let lines = diagnostic.lines;
        let path: String = ansi::strip_control_chars(&diagnostic.file_path.to_string_lossy())
            .chars()
            .filter(|c| !c.is_control())
            .take(240)
            .collect();
        if lines
            .invalid_json_lines
            .saturating_add(lines.invalid_utf8_lines)
            > 0
        {
            notes.push(format!(
                "{path}: skipped {} invalid JSON line(s) and {} invalid UTF-8 line(s); repair the source file, then rerun `recall index` (use `recall rebuild` if size and mtime are unchanged)",
                lines.invalid_json_lines, lines.invalid_utf8_lines,
            ));
        }
        if lines.incomplete_tail_lines > 0 {
            notes.push(format!(
                "{path}: {} incomplete final line(s), possibly still being written; wait for the next append, then rerun `recall index`; if the writer has stopped, repair the source file",
                lines.incomplete_tail_lines,
            ));
        }
        if diagnostic.read_error {
            notes.push(format!(
                "{path}: 1 file could not be read; check file access and UTF-8 path encoding, then rerun `recall index`; existing indexed data was retained",
            ));
        }
        let mut row = json!(lines);
        row["file_path"] = path.into();
        row["source"] = json!(diagnostic.source);
        row["read_error"] = diagnostic.read_error.into();
        rows.push(row);
    }
    rows
}

fn index_output(
    embed: Result<embedder::EmbedResult, DegradedReason>,
    skipped_roots: Vec<Value>,
    preserved_embedded: usize,
    diagnostics: Vec<Value>,
    notes: &mut Vec<String>,
    observations: Value,
) -> CommandOutput {
    let result = embed.unwrap_or_else(|reason| {
        notes.push(reason.user_note());
        embedder::EmbedResult::default()
    });
    if result.failed_count > 0 {
        notes.push(format!(
            "{n} chunk(s) failed to embed (batch inference failed); rerun `recall index` to retry",
            n = result.failed_count,
        ));
    }
    if preserved_embedded > 0 {
        notes.push(format!(
            "preserved embeddings for {preserved_embedded} session(s) the model could not rebuild this run — semantic search for them stays intact; re-run `recall index` once the model can embed again to refresh any that changed"
        ));
    }
    let mut data = json!(result);
    data["preserved_embedded"] = preserved_embedded.into();
    data["skipped_roots"] = Value::Array(skipped_roots);
    data["parse_diagnostics"] = Value::Array(diagnostics);
    data["observations"] = observations;
    CommandOutput::ok(data)
}

pub(crate) fn index_and_report_observed(
    db_path: &Option<PathBuf>,
    opts: &indexer::IndexOptions,
    load_embedder: impl FnOnce() -> EmbedderLoad + Send,
    observer: index_observer::Observer,
) -> Result<CommandOutput> {
    collect_warnings(|notes| {
        let pipeline = observer.stage("total");
        let path = resolve_db_path(db_path)?;
        let opening = observer.stage("database_open");
        let mut conn = open_or_create_db(&path)?;
        opening.finish("complete");

        let (stats, load_result) = thread::scope(|scope| -> Result<_> {
            let loading = observer.stage("model_load_probe");
            let loader = scope.spawn(|| {
                let start = Instant::now();
                let loaded = load_embedder().and_then(|embedder| {
                    embedder
                        .probe_document()
                        .map(|_| embedder)
                        .map_err(probe_failure("embedder inference probe: embed_document"))
                });
                (loaded, start.elapsed())
            });
            let mut load_result = None;
            let embed_capable = || {
                let waiting = observer.stage("model_load_probe_wait");
                let (loaded, duration) = loader
                    .join()
                    .unwrap_or_else(|payload| panic::resume_unwind(payload));
                waiting.finish("complete");
                let state = if loaded.is_ok() {
                    "ready"
                } else {
                    "unavailable; embedding deferred"
                };
                loading.finish_measured(state, duration);
                load_result.insert(loaded).is_ok()
            };
            let stats =
                indexer::index_from_dirs_observed(&mut conn, opts, embed_capable, &observer)?;
            Ok((
                stats,
                load_result.context("the model load was not awaited")?,
            ))
        })?;
        observer.set_counts([("sessions_stored", stats.total_sessions)]);
        let skipped_roots = report_indexed_sessions(&stats, observer.detailed(), notes);

        let (created, diagnostics) = indexer::settle(&mut conn, &observer)?;
        let diagnostics = report_parse_diagnostics(&diagnostics, notes);
        let created = created + observer.recorded_count("chunks_reconciled_created_committed");
        if observer.detailed() {
            if created > 0 {
                eprintln!("Created {created} chunks");
            } else {
                eprintln!("Chunks up to date");
            }
        }
        if opts.force {
            fix_orphan_embeddings(&conn)?;
        }

        let embed = match load_result {
            Ok(embedder) => Ok(embedder::embed_pending_observed(
                &mut conn,
                embedder.as_ref(),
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
        let maintenance = if stats.bulk_run {
            compact_index(&conn, &observer)
        } else {
            None
        };
        pipeline.finish("complete; see counts for deferred or failed work");
        drop(conn);
        let observations = observer.snapshot();
        drop(observer);
        let mut output = index_output(
            embed,
            skipped_roots,
            stats.preserved_embedded,
            diagnostics,
            notes,
            observations,
        );
        output.notes.extend(maintenance);
        Ok(output)
    })
}

fn compact_index(conn: &Connection, observer: &index_observer::Observer) -> Option<String> {
    let compaction = observer.stage("compaction");
    match compact_and_checkpoint(conn) {
        Ok(0) => {
            compaction.finish("complete");
            None
        }
        Ok(_) => {
            compaction.finish("compacted; write-ahead log not emptied");
            Some("compacted the index, but could not empty its write-ahead log because another connection is still reading it; searches may stay slower until the next `recall index` writes to the index".into())
        }
        Err(error) => {
            compaction.finish("failed; indexed data kept uncompacted");
            Some(format!(
                "could not compact the index ({}); indexed sessions and embeddings are kept, and the next `recall rebuild` or `recall index` that ingests {} or more files compacts it again",
                format!("{error:#}").replace(['\n', '\r'], " "),
                indexer::BULK_RUN_MIN_FILES
            ))
        }
    }
}

fn report_indexed_sessions(
    stats: &indexer::IndexStats,
    detailed: bool,
    notes: &mut Vec<String>,
) -> Vec<Value> {
    if detailed {
        if stats.indexed > 0 {
            eprintln!(
                "Indexed {} sessions in {:.1}s",
                stats.indexed, stats.elapsed_secs
            );
        } else if stats.unresolved_files > 0 {
            eprintln!(
                "{} sessions stored; {} file(s) with unresolved parsing diagnostics",
                stats.total_sessions, stats.unresolved_files
            );
        } else {
            eprintln!("{} sessions up to date", stats.total_sessions);
        }
    }
    stats
        .skipped_roots
        .iter()
        .map(|root| {
            notes.push(root.note());
            json!(root)
        })
        .collect()
}

#[cfg(test)]
mod tests;
