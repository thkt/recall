use std::path::PathBuf;
use std::thread;
use std::{env, panic};

use anyhow::Result;
use clap::Parser;

use crate::commands::{ReadIndex, identity_mismatch_note, resolve_db_path};
use crate::envelope::CommandOutput;
use crate::error::{RecallError, collect_warnings};
use crate::model::{self, EmbedderLoad};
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

fn search_idle_output(notes: &mut Vec<String>) -> CommandOutput {
    notes.push("No sessions indexed. Run `recall index` first.".into());
    CommandOutput::ok(serde_json::json!({ "results": [] }))
}

impl SearchArgs {
    fn into_query(
        mut self,
        current_id: Option<String>,
        notes: &mut Vec<String>,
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
                notes.push(
                    "--exclude-current has no effect: CLAUDE_CODE_SESSION_ID is not set".into(),
                );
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
    collect_warnings(|notes| {
        let (query, options) = args.into_query(env::var("CLAUDE_CODE_SESSION_ID").ok(), notes)?;
        let path = resolve_db_path(db_path)?;

        if !path.exists() {
            return Ok(search_idle_output(notes));
        }

        let index = ReadIndex::open(&path)?;
        let conn = &index.conn;
        if index.is_never_indexed()?
            || db::read_scalar(conn, "SELECT NOT EXISTS(SELECT 1 FROM sessions)", [])?
        {
            return Ok(search_idle_output(notes).with_degraded_note(index.stale_note));
        }

        let query = match turn {
            Some(turn) => turn,
            None => search::Query::parse(query.as_deref())?,
        };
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
                                format!("semantic search unavailable: {}", reason.user_note())
                            })
                    });
                    result.map_err(|note| notes.push(note)).ok()
                }
            })
        })?;
        let results = outcome.results;

        if outcome.vec_degraded {
            notes.push("semantic search unavailable: vector query failed at runtime; results are text-only".into());
        }

        if outcome.results_incomplete {
            notes.push("results may be incomplete: some matched sessions that could have ranked in these results were excluded because their index rows were unreadable or carry an unrecognized source. Run `recall doctor` to check the index before reindexing".into());
        }

        let automated = outcome.excluded_automated;
        let mut output = CommandOutput::ok(render_results(results));
        if automated > 0 {
            output.notes.push(format!(
                "{automated} automated session(s) matching this search were excluded by default; use --include-automated to include them"
            ));
        }

        Ok(output.with_degraded_note(index.stale_note))
    })
}

fn render_results(results: Vec<search::SearchResult>) -> serde_json::Value {
    let mut rows = Vec::with_capacity(results.len());
    for r in results {
        let s = &r.session;
        let mut row = serde_json::json!(s);
        let session_id = ansi::strip_control_chars(&s.session_id);
        if session_id.starts_with(ansi::strip_control_chars(&s.slug).as_ref()) {
            row.as_object_mut().unwrap().remove("slug");
        }
        let file_path = ansi::strip_control_chars(&s.file_path);
        if let Some((prefix, _)) = file_path.split_once("/subagents/")
            && let Some(parent) = prefix.rsplit('/').next()
            && !parent.is_empty()
        {
            row["parent_session_id"] = parent.into();
        }
        row["inspect"] = inspect_hint(&session_id, r.turn.as_ref()).into();
        row["excerpt"] = r.excerpt.into();
        row["chunk"] = r.chunk_id.into();
        rows.push(row);
    }
    serde_json::Value::from_iter([("results", rows)])
}

pub(crate) fn inspect_hint(session_id: &str, turn: Option<&(i64, String)>) -> String {
    match turn {
        Some((id, digest)) => {
            format!("recall show --chunk {id} --window 0 --verify {digest}")
        }
        None => format!("recall show {session_id}"),
    }
}

#[cfg(test)]
mod tests;
