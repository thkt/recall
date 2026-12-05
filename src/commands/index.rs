use std::env;
use std::path::PathBuf;

use anyhow::{Context, Result};
use rusqlite::Connection;
use serde_json::{Value, json};

use crate::commands::{open_or_create_db, resolve_db_path, search_degraded_note};
use crate::db::{compact_and_checkpoint, fix_orphan_embeddings};
use crate::envelope::{CommandOutput, Note};
use crate::model::{DegradedReason, EmbedderLoad, ModelHost, probe_failure, resident};
use crate::runtime::{home_dir, info, warning};
use crate::{ansi, embedder, index_observer, indexer};

pub(crate) fn index_and_report(
    db_path: &Option<PathBuf>,
    force: bool,
    options: embedder::EmbedOptions,
    host: &ModelHost<'_>,
) -> Result<CommandOutput> {
    let home = home_dir().context("Could not determine home directory")?;
    let opts = indexer::IndexOptions::resolve(&home, force, |key| env::var_os(key));
    index_and_report_observed(
        db_path,
        &opts,
        || {
            if !force && let Some(model) = resident::connect() {
                return Ok(model);
            }
            index_embedder(host)
        },
        options,
        index_observer::Observer::stderr(),
    )
}

pub(crate) fn index_embedder(host: &ModelHost<'_>) -> EmbedderLoad {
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
        if lines
            .invalid_json_lines
            .saturating_add(lines.invalid_utf8_lines)
            > 0
        {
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
        let mut row = json!(lines);
        row["file_path"] = path.into();
        row["source"] = json!(diagnostic.source);
        row["read_error"] = diagnostic.read_error.into();
        report.rows.push(row);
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
    let result = embed.unwrap_or_else(|reason| {
        let note = search_degraded_note(reason);
        info(&note);
        notes.push(Note::shown(note));
        embedder::EmbedResult::default()
    });
    if result.failed_count > 0 {
        notes.push(Note::new(format!(
            "{n} chunk(s) failed to embed (batch inference failed); rerun `recall index` to retry",
            n = result.failed_count,
        )));
    }
    notes.extend(skipped_roots.notes);
    if preserved_embedded > 0 {
        let note = format!(
            "preserved embeddings for {preserved_embedded} session(s) the model could not rebuild this run — semantic search for them stays intact; re-run `recall index` once the model can embed again to refresh any that changed"
        );
        info(&note);
        notes.push(Note::shown(note));
    }
    notes.extend(diagnostics.notes);
    let mut data = json!(result);
    data["preserved_embedded"] = preserved_embedded.into();
    data["skipped_roots"] = Value::Array(skipped_roots.rows);
    data["parse_diagnostics"] = Value::Array(diagnostics.rows);
    data["observations"] = observations;
    CommandOutput::with_warnings(String::new(), data, notes)
}

pub(crate) fn index_and_report_observed(
    db_path: &Option<PathBuf>,
    opts: &indexer::IndexOptions,
    load_embedder: impl FnOnce() -> EmbedderLoad,
    embed_options: embedder::EmbedOptions,
    observer: index_observer::Observer,
) -> Result<CommandOutput> {
    let pipeline = observer.stage("total");
    let path = resolve_db_path(db_path)?;
    let opening = observer.stage("database_open");
    let mut conn = open_or_create_db(&path)?;
    opening.finish("complete");

    let loading = observer.stage("model_load_probe");
    let load_result = load_embedder().and_then(|embedder| {
        embedder
            .probe_document()
            .map(|_| embedder)
            .map_err(probe_failure("embedder inference probe: embed_document"))
    });
    loading.finish(if load_result.is_ok() {
        "ready"
    } else {
        "unavailable; embedding deferred"
    });

    let stats = indexer::index_from_dirs_observed(&mut conn, opts, load_result.is_ok(), &observer)?;
    observer.set_counts([("sessions_stored", stats.total_sessions)]);
    let skipped_roots = report_indexed_sessions(&stats);

    let (created, diagnostics) = indexer::settle(&mut conn, stats.seen_paths, &observer)?;
    let diagnostics = report_parse_diagnostics(&diagnostics);
    if created > 0 {
        eprintln!("Created {created} chunks");
    } else {
        info("Chunks up to date");
    }
    if opts.force {
        fix_orphan_embeddings(&conn)?;
    }

    let embed = match load_result {
        Ok(embedder) => Ok(embedder::embed_pending_observed(
            &mut conn,
            embedder.as_ref(),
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
    if stats.bulk_run {
        compact_index(&conn, &observer);
    }
    pipeline.finish("complete; see counts for deferred or failed work");
    drop(conn);
    let observations = observer.snapshot();
    drop(observer);
    Ok(index_output(
        embed,
        skipped_roots,
        stats.preserved_embedded,
        diagnostics,
        observations,
    ))
}

fn compact_index(conn: &Connection, observer: &index_observer::Observer) {
    let compaction = observer.stage("compaction");
    let warning = match compact_and_checkpoint(conn) {
        Ok(0) => return compaction.finish("complete"),
        Ok(_) => {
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
    info(&main_msg);
    let mut report = IndexWarnings::default();
    for root in &stats.skipped_roots {
        report.warn(root.note());
        report.rows.push(json!(root));
    }
    report
}

#[cfg(test)]
mod tests;
