use std::assert_matches;
use std::fs;
use std::path::Path;

use super::*;

#[test]
fn search_without_a_query_or_file_is_rejected_when_arguments_are_parsed() {
    assert!(Cli::try_parse_from(["recall", "search"]).is_err());
    assert!(Cli::try_parse_from(["recall", "search", "--file", "a.rs"]).is_ok());
    assert!(Cli::try_parse_from(["recall", "search", "auth"]).is_ok());
}

#[test]
fn explicit_commands_and_search_shorthand_reach_the_cli_parser() {
    let parse = |args: &[&str]| parse_cli(args.iter().map(OsString::from).collect()).unwrap();
    assert_matches!(
        parse(&["recall", "rebuild"]).command,
        Some(Command::Rebuild(_))
    );
    for (args, fix) in [
        (&["recall", "doctor"][..], false),
        (&["recall", "doctor", "--fix"], true),
    ] {
        assert_matches!(parse(args).command, Some(Command::Doctor { fix: actual }) if actual == fix);
    }
    assert_matches!(parse(&["recall", "embed"]).command, Some(Command::Search(args)) if args.query.as_deref() == Some("embed"));
    let cli = parse(&[
        "recall",
        "--db-path",
        "doctor",
        "--model-manifest=x",
        "embed",
        "--limit",
        "2",
    ]);
    assert_eq!(cli.db_path.as_deref(), Some(Path::new("doctor")));
    assert_eq!(cli.model_manifest.as_deref(), Some(Path::new("x")));
    assert_matches!(cli.command, Some(Command::Search(args)) if args.query.as_deref() == Some("embed") && args.options.limit == 2);
}

#[test]
fn shorthand_leaves_every_registered_command_including_help_unchanged() {
    use clap::CommandFactory;
    let mut cli = Cli::command();
    cli.build();
    for sub in cli.get_subcommands() {
        let expected = ["recall", sub.get_name()].map(OsString::from);
        let mut args = expected.to_vec();
        expand_shorthand(&mut args);
        assert_eq!(args, expected);
    }
}

#[path = "../../tests/support/degraded_causes.rs"]
mod degraded_causes;

#[test]
fn source_diagnostics_preserve_causes_and_suggest_existing_commands() {
    use commands::doctor::{FIX_ORPHAN_CHUNKS, FIX_ORPHAN_EMBEDDINGS};
    use commands::search::inspect_hint;

    for command in [
        model::DOWNLOAD_COMMAND,
        FIX_ORPHAN_CHUNKS,
        FIX_ORPHAN_EMBEDDINGS,
        &inspect_hint("session-id", None),
        &inspect_hint("session-id", Some(&(42, "a".repeat(64)))),
    ] {
        assert_command_parses(command);
    }
    let src = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
    assert!(src.join("main.rs").is_file());
    check_source_diagnostics(src, true);
}

fn assert_command_parses(command: &str) {
    assert_eq!(
        command.split_whitespace().next(),
        Some("recall"),
        "{command}"
    );
    match Cli::try_parse_from(command.split_whitespace()) {
        Ok(cli) => assert!(cli.command.is_some(), "missing subcommand in {command}"),
        Err(error) => assert_eq!(
            error.kind(),
            ClapErrorKind::DisplayHelp,
            "{command}: {error}"
        ),
    }
}

fn check_source_diagnostics(dir: &Path, production: bool) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy();
        if path.is_dir() {
            check_source_diagnostics(&path, production && name != "tests");
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            let source = fs::read_to_string(&path).unwrap();
            let hits = degraded_causes::scan_bare_map_err_into_degraded(&source);
            assert!(
                hits.is_empty(),
                "degraded error lost its cause at {path:?} lines {hits:?}"
            );
            if !production || name.ends_with("tests.rs") {
                continue;
            }
            for (start, _) in source.match_indices("`recall ") {
                let (command, _) = source[start + 1..]
                    .split_once('`')
                    .expect("closing backtick");
                assert_command_parses(command);
            }
        }
    }
}

#[path = "../../tests/support/query_cases.rs"]
mod query_cases;

#[test]
fn every_boolean_query_and_session_round_trips_in_process() {
    use crate::test_support::{TestSql as _, command_index};

    let records = query_cases::records();
    let (_dir, path) = command_index(|conn| {
        for (id, _, text) in &records {
            conn.seed_session(id);
            conn.seed_message(id.as_str(), "user", text);
        }
    });
    query_cases::check(&records, true, |args| {
        let mut cli =
            Cli::try_parse_from(["recall"].into_iter().chain(args.iter().copied())).unwrap();
        cli.db_path = Some(path.clone());
        if let Some(Command::Search(search)) = &mut cli.command {
            search.include_current = true;
        }
        let out = dispatch(cli, &model::HOST).unwrap();
        serde_json::to_value(out).unwrap()["data"].take()
    });
}

#[test]
fn index_commands_use_a_summary_only_on_a_terminal_without_json() {
    for (cmd, expected) in [("index", Format::Index), ("rebuild", Format::Rebuild)] {
        for flags in [
            vec![],
            vec!["--verbose"],
            vec!["--json"],
            vec!["--json", "--verbose"],
        ] {
            let cli = Cli::try_parse_from(["recall", cmd].into_iter().chain(flags.iter().copied()))
                .unwrap();
            let json = flags.contains(&"--json");
            assert_eq!(cli.format(true), if json { Format::Json } else { expected });
            assert_eq!(cli.format(false), Format::Json);
            for (stdout, stderr) in [(true, true), (true, false), (false, true), (false, false)] {
                let observer = cli.index_observer(stdout, stderr);
                assert_eq!(observer.detailed(), flags.contains(&"--verbose"));
                let bar = observer.progress_bar("Scanning logs", None);
                if stdout && stderr && !json && !cli.verbose {
                    assert_eq!(bar.unwrap().prefix().trim(), format!("recall {cmd}"));
                } else {
                    assert!(bar.is_none());
                }
            }
        }
    }
    assert_eq!(
        Cli::try_parse_from(["recall", "status"])
            .unwrap()
            .format(true),
        Format::Json
    );
}
