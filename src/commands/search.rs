use std::borrow::Cow;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::{env, panic};

use anyhow::Result;
use clap::Parser;

use crate::commands::{ReadIndex, identity_mismatch_note, resolve_db_path};
use crate::date::format_timestamp;
use crate::envelope::{CommandOutput, Note};
use crate::error::RecallError;
use crate::model::{self, EmbedderLoad};
use crate::runtime::{info, warning};
use crate::{ansi, db, search};

#[derive(Debug, Parser)]
pub(crate) struct SearchArgs {
    /// Search query. Optional when `--file` is given: a query-less
    /// `--file <path>` lists the sessions that touched the path, newest
    /// first.
    #[arg(required_unless_present = "file")]
    pub(crate) query: Option<String>,

    #[arg(long, conflicts_with_all = ["question", "partial"], help = "Match all 2–16 distinct plain terms across a question and one reply, at least one on each side (text only)")]
    pub(crate) turn: bool,

    #[command(flatten)]
    pub(crate) options: search::SearchOptions,

    /// Exclude the invoking Claude Code session from results. Default when
    /// CLAUDE_CODE_SESSION_ID is set (recall run from inside a session).
    #[arg(long, conflicts_with_all = ["include_current", "only_current"])]
    pub(crate) exclude_current: bool,

    /// Include the invoking session even when CLAUDE_CODE_SESSION_ID is set.
    #[arg(long, conflicts_with_all = ["exclude_current", "only_current"])]
    pub(crate) include_current: bool,

    /// Return only the invoking session (requires CLAUDE_CODE_SESSION_ID).
    #[arg(long, display_order = 7, conflicts_with_all = ["exclude_current", "include_current"])]
    pub(crate) only_current: bool,
}

fn search_idle_output() -> CommandOutput {
    info("No sessions indexed. Run `recall index` first.");
    CommandOutput::ok(String::new(), serde_json::json!({ "results": [] }))
}

impl SearchArgs {
    pub(crate) fn into_query(
        mut self,
        current_id: Option<String>,
    ) -> Result<(Option<String>, search::SearchOptions), RecallError> {
        use search::CurrentSession;
        let id = current_id.filter(|s| !s.trim().is_empty());
        self.options.current = if self.only_current {
            CurrentSession::Only(id.ok_or_else(|| RecallError::Usage(
                "--only-current requires CLAUDE_CODE_SESSION_ID; run recall from inside a Claude Code session".to_owned()
            ))?)
        } else if self.include_current {
            CurrentSession::Ignore
        } else {
            if self.exclude_current && id.is_none() {
                warning("--exclude-current has no effect: CLAUDE_CODE_SESSION_ID is not set");
            }
            id.map_or(CurrentSession::Ignore, CurrentSession::Exclude)
        };
        if let Some(question) = &self.options.question
            && (question.trim().is_empty()
                || self.query.as_deref().is_none_or(|q| q.trim().is_empty()))
        {
            return Err(RecallError::Usage(
                "--question requires both question text and a reply query".into(),
            ));
        }
        Ok((self.query, self.options))
    }
}

pub(crate) fn run_search_with(
    args: SearchArgs,
    db_path: &Option<PathBuf>,
    load_embedder: impl FnOnce() -> EmbedderLoad + Send,
) -> Result<CommandOutput> {
    let turn = args
        .turn
        .then(|| search::Query::turn(args.query.as_deref().unwrap_or_default()))
        .transpose()?;
    let (query, options) = args.into_query(env::var("CLAUDE_CODE_SESSION_ID").ok())?;
    let path = resolve_db_path(db_path)?;

    if !path.exists() {
        return Ok(search_idle_output());
    }

    let index = ReadIndex::open(&path)?;
    let conn = &index.conn;
    if index.is_never_indexed()?
        || db::read_scalar(conn, "SELECT NOT EXISTS(SELECT 1 FROM sessions)", [])?
    {
        return Ok(search_idle_output().with_degraded_note(index.stale_note));
    }

    let query = match turn {
        Some(turn) => turn,
        None => search::Query::parse(query.as_deref())?,
    };
    let mut notes = Vec::new();
    let outcome = thread::scope(|scope| {
        search::search_with_loader(conn, &query, &options, || {
            let loading = model::check_selected_index(conn)
                .map(|_| scope.spawn(load_embedder))
                .map_err(|error| identity_mismatch_note(&error));
            || {
                let result = loading.and_then(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|payload| panic::resume_unwind(payload))
                        .map_err(|reason| {
                            Note::shown(format!(
                                "semantic search unavailable: {}",
                                reason.user_note()
                            ))
                        })
                });
                result.map_err(|note| notes.push(note)).ok()
            }
        })
    })?;
    let results = outcome.results;

    if outcome.vec_degraded {
        notes.push(Note::new(
            "semantic search unavailable: vector query failed at runtime; results are text-only",
        ));
    }

    if outcome.results_incomplete {
        notes.push(Note::new(
            "results may be incomplete: some matched sessions that could have ranked in these results were excluded because their index rows were unreadable or carry an unrecognized source. Run `recall doctor` to check the index before reindexing",
        ));
    }

    let automated = outcome.excluded_automated;
    let (markdown, data) = render_results(results)?;
    let mut output = CommandOutput::with_warnings(markdown, data, notes);
    if automated > 0 {
        output.notes.push(Note::new(format!(
            "{automated} automated session(s) matching this search were excluded by default; use --include-automated to include them"
        )));
    }

    Ok(output.with_degraded_note(index.stale_note))
}

fn render_results(results: Vec<search::SearchResult>) -> Result<(String, serde_json::Value)> {
    let mut rows = Vec::with_capacity(results.len());
    let mut markdown = if results.is_empty() {
        "No matching sessions found.".to_owned()
    } else {
        format!("Found {} sessions:\n\n", results.len())
    };
    for (i, r) in results.into_iter().enumerate() {
        let s = &r.session;
        let date = format_timestamp(s.timestamp);
        let slug = ansi::strip_control_chars(&s.slug);
        let project = ansi::strip_control_chars(&s.project);
        let proj_name = Path::new(project.as_ref())
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown");
        writeln!(
            markdown,
            "[{}] {date} | {slug} | {proj_name} [{}]",
            i + 1,
            s.source
        )?;
        if !project.is_empty() {
            writeln!(markdown, "    {project}")?;
        }
        let session_id = ansi::strip_control_chars(&s.session_id);
        writeln!(markdown, "    ID: {session_id}")?;
        let file_path = ansi::strip_control_chars(&s.file_path);
        if let Some((prefix, _)) = file_path.split_once("/subagents/")
            && let Some(parent) = prefix.rsplit('/').next()
            && !parent.is_empty()
        {
            writeln!(markdown, "    Parent: {parent}")?;
        }
        let excerpt = ansi::strip_control_chars(&r.excerpt);
        for line in excerpt.trim().lines() {
            writeln!(markdown, "    > {line}")?;
        }
        let hint = inspect_hint(&session_id, r.turn.as_ref());
        writeln!(markdown, "    inspect: {hint}\n")?;
        let mut row = serde_json::json!(s);
        row["inspect"] = match session_id {
            Cow::Borrowed(_) => hint,
            Cow::Owned(_) => inspect_hint(&s.session_id, r.turn.as_ref()),
        }
        .into();
        row["excerpt"] = r.excerpt.into();
        row["chunk"] = r.chunk_id.into();
        rows.push(row);
    }
    Ok((markdown, serde_json::Value::from_iter([("results", rows)])))
}

pub(crate) fn inspect_hint(session_id: &str, turn: Option<&(i64, String)>) -> String {
    match turn {
        Some((id, digest)) => {
            format!("recall show {session_id} --chunk {id} --window 0 --verify {digest}")
        }
        None => format!("recall show {session_id}"),
    }
}

#[cfg(test)]
mod tests;
