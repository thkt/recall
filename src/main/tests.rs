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
        Some(Command::Rebuild { .. })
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
        "--json",
        "--db-path",
        "doctor",
        "--model-manifest=x",
        "embed",
        "--limit",
        "2",
    ]);
    assert!(cli.json);
    assert_eq!(cli.db_path.as_deref(), Some(Path::new("doctor")));
    assert_eq!(cli.model_manifest.as_deref(), Some(Path::new("x")));
    assert_matches!(cli.command, Some(Command::Search(args)) if args.query.as_deref() == Some("embed") && args.limit == 2);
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

#[test]
fn every_command_a_message_tells_the_user_to_run_exists() {
    use commands::doctor::{FIX_ORPHAN_CHUNKS, FIX_ORPHAN_EMBEDDINGS};
    use commands::search::inspect_hint;

    for command in [
        model::DOWNLOAD_COMMAND,
        FIX_ORPHAN_CHUNKS,
        FIX_ORPHAN_EMBEDDINGS,
        &inspect_hint("session-id", None),
        &inspect_hint("session-id", Some(42)),
    ] {
        assert_command_parses(command);
    }
    check_quoted_commands(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src")));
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

fn check_quoted_commands(dir: &Path) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy();
        if path.is_dir() {
            if name != "tests" {
                check_quoted_commands(&path);
            }
        } else if path.extension().is_some_and(|ext| ext == "rs") && !name.ends_with("tests.rs") {
            let source = fs::read_to_string(&path).unwrap();
            for (start, _) in source.match_indices("`recall ") {
                let (command, _) = source[start + 1..]
                    .split_once('`')
                    .expect("closing backtick");
                assert_command_parses(command);
            }
        }
    }
}
