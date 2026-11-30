use std::cell::LazyCell;
use std::fmt::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::{env, panic};

use anyhow::Result;
use clap::Args;

use crate::commands::{
    ReadIndex, build_markdown, identity_mismatch_note, resolve_db_path,
    try_load_embedder_cached_with,
};
use crate::date::format_timestamp;
use crate::embedding::Embed;
use crate::envelope::{CommandOutput, Note};
use crate::error::RecallError;
use crate::model::{self, DegradedReason, EmbedderDegraded};
use crate::parser::Source;
use crate::runtime::{done, warning};
use crate::{ansi, search};

#[derive(Debug, Args)]
pub(crate) struct SearchArgs {
    /// Search query. Optional when `--file` is given: a query-less
    /// `--file <path>` lists the sessions that touched the path, newest
    /// first.
    #[arg(required_unless_present = "file")]
    pub(crate) query: Option<String>,

    /// Filter by project path (prefix match)
    #[arg(long)]
    pub(crate) project: Option<String>,

    /// Only sessions from last N days
    #[arg(long, value_parser = clap::value_parser!(i64).range(1..))]
    pub(crate) days: Option<i64>,

    /// Filter by source
    #[arg(long, value_enum)]
    pub(crate) source: Option<Source>,

    /// Restrict to sessions that touched this file (exact path, or a
    /// basename / tail sub-path suffix). While Codex file extraction is
    /// unsupported, Codex sessions record no files and are never matched.
    #[arg(long)]
    pub(crate) file: Option<String>,

    /// Max results (1..=100)
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u16).range(1..=i64::from(search::MAX_LIMIT)))]
    pub(crate) limit: u16,

    /// Exclude the invoking Claude Code session from results. Default when
    /// CLAUDE_CODE_SESSION_ID is set (recall run from inside a session).
    #[arg(long, conflicts_with_all = ["include_current", "only_current"])]
    pub(crate) exclude_current: bool,

    /// Include the invoking session even when CLAUDE_CODE_SESSION_ID is set.
    #[arg(long, conflicts_with_all = ["exclude_current", "only_current"])]
    pub(crate) include_current: bool,

    /// Return only the invoking session (requires CLAUDE_CODE_SESSION_ID).
    #[arg(long, conflicts_with_all = ["exclude_current", "include_current"])]
    pub(crate) only_current: bool,

    /// Include sessions classified automated (hook/script/agent-generated).
    /// Default excludes them.
    #[arg(long)]
    pub(crate) include_automated: bool,
}

fn search_idle_output() -> CommandOutput {
    done("No sessions indexed. Run `recall index` first.");
    CommandOutput::ok(String::new(), serde_json::json!({ "results": [] }))
}

impl SearchArgs {
    fn current_session(&self) -> Result<search::CurrentSession, RecallError> {
        use search::CurrentSession;
        let id = env::var("CLAUDE_CODE_SESSION_ID")
            .ok()
            .filter(|s| !s.trim().is_empty());
        if self.only_current {
            return id.map(CurrentSession::Only).ok_or_else(|| RecallError::Usage(
                "--only-current requires CLAUDE_CODE_SESSION_ID; run recall from inside a Claude Code session".to_owned()
            ));
        }
        if self.include_current {
            return Ok(CurrentSession::Ignore);
        }
        if self.exclude_current && id.is_none() {
            warning("--exclude-current has no effect: CLAUDE_CODE_SESSION_ID is not set");
        }
        Ok(id.map_or(CurrentSession::Ignore, CurrentSession::Exclude))
    }
}

pub(crate) fn run_search(args: SearchArgs, db_path: &Option<PathBuf>) -> Result<CommandOutput> {
    run_search_in(args, db_path, &model::HOST)
}

pub(crate) fn run_search_in(
    args: SearchArgs,
    db_path: &Option<PathBuf>,
    host: &model::ModelHost<'_>,
) -> Result<CommandOutput> {
    run_search_with(args, db_path, || {
        try_load_embedder_cached_with(|| host.load_for_search())
    })
}

type EmbedderLoad = Result<Arc<dyn Embed>, DegradedReason>;

pub(crate) fn run_search_with<F>(
    args: SearchArgs,
    db_path: &Option<PathBuf>,
    load_embedder: F,
) -> Result<CommandOutput>
where
    F: FnOnce() -> EmbedderLoad + Send,
{
    run_search_observing_keyword_search(args, db_path, load_embedder, || {})
}

fn run_search_observing_keyword_search<F>(
    args: SearchArgs,
    db_path: &Option<PathBuf>,
    load_embedder: F,
    before_keyword_search: impl FnOnce(),
) -> Result<CommandOutput>
where
    F: FnOnce() -> EmbedderLoad + Send,
{
    let current = args.current_session()?;
    let query = args.query;
    let path = resolve_db_path(db_path)?;

    if !path.exists() {
        return Ok(search_idle_output());
    }

    let index = ReadIndex::open(&path)?;
    if index.is_never_indexed()? {
        return Ok(index.snapshot.finish(search_idle_output()));
    }
    let conn = &index.conn;

    let session_count: i64 = conn.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0))?;
    if session_count == 0 {
        return Ok(index.snapshot.finish(search_idle_output()));
    }

    let identity = query
        .as_ref()
        .map(|_| model::check_index(conn, model::selected()));

    let options = search::SearchOptions {
        project: args.project,
        days: args.days,
        source: args.source,
        file: args.file,
        limit: args.limit.into(),
        current,
        include_automated: args.include_automated,
        now_ms: None,
    };
    let (outcome, model_note) = thread::scope(|scope| {
        let loading = matches!(identity, Some(Ok(()))).then(|| scope.spawn(load_embedder));
        let load = LazyCell::new(|| {
            loading.map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|payload| panic::resume_unwind(payload))
            })
        });
        let outcome = search::search_awaiting_embedder(
            conn,
            query.as_deref(),
            &options,
            || load.as_ref()?.as_deref().ok(),
            before_keyword_search,
        );
        // Join even when parsing, file listing, or the keyword search finished early.
        let loaded = &*load;
        let note = identity
            .and_then(Result::err)
            .as_ref()
            .map(identity_mismatch_note)
            .or_else(|| {
                let reason = loaded.as_ref()?.as_ref().err()?;
                let message = EmbedderDegraded(*reason).user_note()?;
                Some(Note::shown(format!(
                    "semantic search unavailable: {message}"
                )))
            });
        (outcome, note)
    });
    let outcome = outcome?;
    let degraded = model_note.is_some() || outcome.vec_degraded || outcome.results_incomplete;
    let mut notes: Vec<_> = model_note.into_iter().collect();
    let results = outcome.results;

    if outcome.vec_degraded {
        notes.push(Note::new(
            "semantic search unavailable: vector query failed at runtime; results are text-only",
        ));
    }

    if outcome.results_incomplete {
        notes.push(Note::new(
            "results may be incomplete: some matched sessions that could have ranked in these results were excluded because their index rows were unreadable or carry an unrecognized source; for unreadable rows, run `recall index` to rebuild",
        ));
    }

    let automated = search::count_excluded_automated(conn, query.as_deref(), &options).unwrap_or(0);
    if automated > 0 {
        notes.push(Note::new(format!(
            "{automated} automated session(s) matching this search were excluded by default; use --include-automated to include them"
        )));
    }

    let markdown = render_results(&results);
    let data = serde_json::json!({
        "results": results.iter().map(result_to_json).collect::<Vec<_>>(),
    });

    Ok(index
        .snapshot
        .finish(CommandOutput::with_notes(markdown, data, degraded, notes)))
}

fn extract_parent_session(file_path: &str) -> Option<&str> {
    let idx = file_path.find("/subagents/")?;
    let prefix = &file_path[..idx];
    prefix
        .rsplit('/')
        .next()
        .filter(|parent| !parent.is_empty())
}

fn format_result(w: &mut impl Write, i: usize, r: &search::SearchResult) -> fmt::Result {
    let s = &r.session;
    let date = format_timestamp(s.timestamp);
    let slug = ansi::strip_control_chars(&s.slug);
    let project = ansi::strip_control_chars(&s.project);
    let proj_name = Path::new(project.as_ref())
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown");
    writeln!(
        w,
        "[{}] {} | {} | {} [{}]",
        i + 1,
        date,
        slug,
        proj_name,
        s.source
    )?;
    if !project.is_empty() {
        writeln!(w, "    {project}")?;
    }
    let session_id = ansi::strip_control_chars(&s.session_id);
    writeln!(w, "    ID: {session_id}")?;
    let file_path = ansi::strip_control_chars(&s.file_path);
    if let Some(parent) = extract_parent_session(&file_path) {
        writeln!(w, "    Parent: {parent}")?;
    }
    let excerpt = ansi::strip_control_chars(&r.excerpt);
    for line in excerpt.trim().lines() {
        writeln!(w, "    > {line}")?;
    }
    writeln!(w, "    inspect: {}", inspect_hint(&session_id, r.chunk_id))?;
    writeln!(w)?;
    Ok(())
}

fn render_results(results: &[search::SearchResult]) -> String {
    if results.is_empty() {
        return "No matching sessions found.".to_owned();
    }

    build_markdown(|buf| {
        writeln!(buf, "Found {} sessions:\n", results.len())?;
        for (i, r) in results.iter().enumerate() {
            format_result(buf, i, r)?;
        }
        Ok(())
    })
}

pub(crate) fn inspect_hint(session_id: &str, chunk_id: Option<i64>) -> String {
    match chunk_id {
        Some(id) => format!("recall show {session_id} --chunk {id} --window 3"),
        None => format!("recall show {session_id}"),
    }
}

fn result_to_json(r: &search::SearchResult) -> serde_json::Value {
    let s = &r.session;
    serde_json::json!({
        "session_id": s.session_id,
        "project": s.project,
        "slug": s.slug,
        "source": s.source.to_string(),
        "timestamp": s.timestamp,
        "excerpt": r.excerpt,
        "chunk": r.chunk_id,
        "inspect": inspect_hint(&s.session_id, r.chunk_id),
    })
}

#[cfg(test)]
mod tests;
