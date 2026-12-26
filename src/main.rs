mod ansi;
mod batch;
mod classify;
mod commands;
mod date;
mod db;
mod embedder;
mod embedding;
mod envelope;
mod error;
mod fts_query;
mod index_observer;
mod indexer;
mod model;
mod output;
mod parser;
mod runtime;
mod search;
mod static_embedding;
#[cfg(test)]
mod test_support;
mod turn;

use std::env;
use std::ffi::OsString;
use std::io::{self, IsTerminal};
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Result;
use clap::error::ErrorKind as ClapErrorKind;
use clap::{Parser, Subcommand};

use crate::envelope::CommandOutput;
use crate::error::RecallError;
use crate::model::{ModelHost, download_and_verify_model};
use crate::output::Format;
use crate::runtime::init_subscriber;

const LOG_FILTER_VERBOSE: &str = "recall=info";
const LOG_FILTER_DEFAULT: &str = "recall=warn";

#[derive(Parser)]
#[command(
    name = "recall",
    version,
    about = "Search past Claude Code and Codex sessions"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// Show diagnostic output
    #[arg(long, short, global = true)]
    verbose: bool,

    /// Database file path (default: <data dir>/recall/indexes/<model-identity>/recall.db, where
    /// <data dir> is an absolute XDG_DATA_HOME or ~/.local/share; `recall status --verbose` prints
    /// the path in use; env: RECALL_DB)
    #[arg(long, env = "RECALL_DB", global = true)]
    db_path: Option<PathBuf>,

    /// Pinned embedding model manifest; it must match what this binary can encode.
    #[arg(long, env = "RECALL_MODEL_MANIFEST", global = true)]
    model_manifest: Option<PathBuf>,
}

#[derive(Debug, clap::Args)]
struct IndexArgs {
    #[arg(
        long,
        help = "Print JSON and disable progress (automatic when stdout is redirected)"
    )]
    json: bool,
}

impl Cli {
    fn index_observer(&self, stdout_tty: bool, stderr_tty: bool) -> index_observer::Observer {
        if self.verbose {
            return index_observer::Observer::stderr();
        }
        match self.format(stdout_tty && stderr_tty) {
            Format::Index => index_observer::Observer::human(false),
            Format::Rebuild => index_observer::Observer::human(true),
            _ => index_observer::Observer::default(),
        }
    }

    fn format(&self, terminal: bool) -> Format {
        match self.command {
            Some(Command::Index(IndexArgs { json: false })) if terminal => Format::Index,
            Some(Command::Rebuild(IndexArgs { json: false })) if terminal => Format::Rebuild,
            Some(Command::Model(ModelCommand::Manifest)) => Format::Manifest,
            _ => Format::Json,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    #[command(about = "Write local indexed conversations as JSONL")]
    Export,
    #[command(about = "Import conversations from a recall JSONL export")]
    Import { file: PathBuf },
    /// Parse, chunk, and embed new session logs (incremental).
    Index(IndexArgs),
    /// Re-parse and re-embed every present session; a missing or unreadable
    /// source root keeps its existing index.
    Rebuild(IndexArgs),
    /// Manage the embedding model.
    #[command(subcommand)]
    Model(ModelCommand),
    /// Search indexed sessions (default when query is provided)
    #[command(
        after_help = r#"Use `recall search '"Orion"'` for a literal name without loading the model.
Use `recall search Orion` to include semantic matches when available.
Try a name from a relevant excerpt or a synonym separately. If 10 results still fall short, try --limit 20.
After a rename, search the new name on its own and verify the connection in the original exchange.
For the latest decision, read each candidate with `recall show <SESSION_ID>`. A verified exchange can miss later corrections."#
    )]
    Search(commands::search::SearchArgs),
    /// Show a full session or verify an exchange from a search result
    Show {
        /// Session ID or prefix. Optional with --chunk and --verify.
        #[arg(required_unless_present = "chunk")]
        session_id: Option<String>,
        #[arg(
            long,
            requires = "verify",
            help = "Show the exchange identified by --chunk and --verify"
        )]
        chunk: Option<i64>,
        #[arg(
            long,
            requires = "chunk",
            help = "Verify the original turn from a search result and read it in full"
        )]
        verify: Option<String>,
        /// Per-side neighbor count around the anchored chunk (requires --chunk)
        #[arg(long, requires = "chunk", default_value_t = commands::show::DEFAULT_WINDOW)]
        window: i64,
    },
    /// Classify existing sessions from source provenance and their first user turn
    Classify {
        /// Re-classify every session (default: only unclassified)
        #[arg(long)]
        all: bool,
        /// Report what would change without writing
        #[arg(long)]
        dry_run: bool,
    },
    /// Show index and embedding status
    Status,
    /// Check the index and test the selected model without downloading it.
    Doctor {
        /// Remove only orphaned embeddings in a compatible index.
        /// Use `recall model download` separately to install or restore the model.
        #[arg(long)]
        fix: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ModelCommand {
    /// Download the embedding model and verify it loads.
    Download,
    /// Print the selected pinned manifest for archiving, updates, or rollback.
    Manifest,
}

fn expand_shorthand(args: &mut Vec<OsString>) {
    let mut tokens = args.iter().enumerate().skip(1);
    while let Some((position, token)) = tokens.next() {
        match token.to_str() {
            Some("--db-path" | "--model-manifest") => {
                tokens.next();
            }
            Some("--verbose" | "-v") => {}
            Some(s) if s.starts_with("--db-path=") || s.starts_with("--model-manifest=") => {}
            Some(s) if !s.starts_with('-') && s != "help" && !Command::has_subcommand(s) => {
                args.insert(position, "search".into());
                return;
            }
            _ => return,
        }
    }
}

fn parse_cli(mut args: Vec<OsString>) -> Result<Cli, ExitCode> {
    expand_shorthand(&mut args);
    Cli::try_parse_from(args).map_err(|err| match err.kind() {
        ClapErrorKind::DisplayHelp | ClapErrorKind::DisplayVersion => {
            let _ = err.print();
            ExitCode::SUCCESS
        }
        _ => output::fail(RecallError::Usage(err.to_string()).into()),
    })
}

fn run(cli: Cli) -> Result<CommandOutput> {
    model::select(cli.model_manifest.as_deref())
        .map_err(|e| RecallError::DataError(format!("invalid model manifest: {e}")))?;
    let default_filter = if cli.verbose {
        LOG_FILTER_VERBOSE
    } else {
        LOG_FILTER_DEFAULT
    };
    init_subscriber(default_filter);
    dispatch(cli, &model::HOST)
}

fn dispatch(cli: Cli, host: &ModelHost<'_>) -> Result<CommandOutput> {
    let db_path = || commands::resolve_db_path(&cli.db_path);
    match cli.command {
        Some(Command::Export) => indexer::transfer::export(&db_path()?),
        Some(Command::Import { file }) => indexer::transfer::import(&db_path()?, &file),
        Some(Command::Index(_) | Command::Rebuild(_)) => {
            let force = matches!(cli.command, Some(Command::Rebuild(_)));
            let observer =
                cli.index_observer(io::stdout().is_terminal(), io::stderr().is_terminal());
            commands::index::index_and_report(&cli.db_path, force, host, observer)
        }
        Some(Command::Model(ModelCommand::Download)) => {
            download_and_verify_model()?;
            Ok(CommandOutput::ok(serde_json::Value::Null))
        }
        Some(Command::Model(ModelCommand::Manifest)) => {
            Ok(CommandOutput::ok(serde_json::to_value(model::selected())?))
        }
        Some(Command::Search(args)) => {
            commands::search::run_search_with(args, &cli.db_path, || host.load_cached())
        }
        Some(Command::Show {
            session_id,
            chunk,
            verify,
            window,
        }) => commands::show::run_show(
            session_id.as_deref(),
            cli.verbose,
            chunk.zip(verify.as_deref()),
            window,
            &db_path()?,
        ),
        Some(Command::Classify { all, dry_run }) => {
            commands::classify::run_classify(all, dry_run, &db_path()?)
        }
        Some(Command::Status) => {
            commands::status::run_status_with(cli.verbose, &db_path()?, || host.artifacts_ready())
        }
        Some(Command::Doctor { fix }) => {
            commands::doctor::run_doctor(cli.verbose, fix, &db_path()?, host)
        }
        None => Err(RecallError::Usage(
            "A search query is required. Usage: recall search \"query\" or recall index".to_owned(),
        )
        .into()),
    }
}

fn main() -> ExitCode {
    let cli = match parse_cli(env::args_os().collect()) {
        Ok(cli) => cli,
        Err(code) => return code,
    };
    let format = cli.format(io::stdout().is_terminal());
    let export = matches!(cli.command, Some(Command::Export));
    match run(cli) {
        Ok(_) if export => ExitCode::SUCCESS,
        Err(err)
            if export
                && err
                    .downcast_ref::<io::Error>()
                    .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe) =>
        {
            ExitCode::SUCCESS
        }
        result => output::finish(result, format),
    }
}

#[cfg(test)]
#[path = "main/tests.rs"]
mod tests;
