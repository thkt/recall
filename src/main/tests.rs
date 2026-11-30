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
    let mut unknown = Vec::new();
    for (file, word) in commands_named_in(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"))) {
        if !KNOWN_SUBCOMMANDS.contains(&word.as_str()) {
            unknown.push(format!("{}: `recall {word}`", file.display()));
        }
    }
    assert!(
        unknown.is_empty(),
        "messages name commands that do not exist, which shorthand expansion runs as a search query (`recall embed` becomes `recall search embed`): {unknown:?}"
    );
}

fn commands_named_in(dir: &Path) -> Vec<(PathBuf, String)> {
    let mut named = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if path.is_dir() {
            named.extend(commands_named_in(&path));
        } else if name.ends_with(".rs") && !name.ends_with("tests.rs") {
            let source = fs::read_to_string(&path).unwrap();
            for rest in source.split("`recall ").skip(1) {
                let word: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_lowercase() || *c == '-')
                    .collect();
                if !word.is_empty() && !word.starts_with('-') {
                    named.push((path.clone(), word));
                }
            }
        }
    }
    named
}
