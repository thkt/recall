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
fn rebuild_parses_as_its_own_subcommand() {
    let cli = Cli::try_parse_from(["recall", "rebuild"]).unwrap();
    assert_matches!(cli.command, Some(Command::Rebuild { .. }));
}

#[test]
fn rebuild_is_not_rewritten_into_a_search_query() {
    let args: Vec<OsString> = ["recall", "rebuild"].iter().map(OsString::from).collect();
    assert!(try_expand_shorthand(&args).is_none());
}

#[test]
fn doctor_recognized_by_shorthand_expansion() {
    let args: Vec<OsString> = ["recall", "doctor"].iter().map(OsString::from).collect();
    assert!(try_expand_shorthand(&args).is_none());
    let cli = Cli::try_parse_from(["recall", "doctor"]).unwrap();
    assert_matches!(cli.command, Some(Command::Doctor { fix: false }));
}

#[test]
fn doctor_fix_flag_parses() {
    let cli = Cli::try_parse_from(["recall", "doctor", "--fix"]).unwrap();
    assert_matches!(cli.command, Some(Command::Doctor { fix: true }));
}

#[test]
fn embed_token_shorthand_expands_to_search() {
    let args: Vec<OsString> = ["recall", "embed"].iter().map(OsString::from).collect();
    let expected: Vec<OsString> = ["recall", "search", "embed"]
        .iter()
        .map(OsString::from)
        .collect();
    assert_eq!(try_expand_shorthand(&args), Some(expected));
}

#[test]
fn known_subcommands_covers_every_clap_subcommand() {
    use clap::CommandFactory;
    for sub in Cli::command().get_subcommands() {
        let name = sub.get_name();
        assert!(
            KNOWN_SUBCOMMANDS.contains(&name),
            "clap subcommand `{name}` is missing from KNOWN_SUBCOMMANDS; \
                 shorthand expansion will rewrite `recall {name}` to a search query"
        );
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
