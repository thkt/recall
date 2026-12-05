use super::*;
use crate::db::read_tuples;

pub(super) fn labels(conn: &Connection) -> Vec<(String, Option<String>)> {
    read_tuples(
        conn,
        "SELECT session_id, session_type FROM sessions ORDER BY session_id",
    )
    .unwrap()
}

#[test]
fn stored_markers_classify_only_the_first_turn_prefix_and_origin_always_wins() {
    let automated = [
        "\n            <command-message>clear</command-message>",
        "<user_action>\n  <context>review</context>",
        "<local-command-stdout>Goodbye!</local-command-stdout>",
        "<local-command-caveat>read me",
        "<bash-input>git push</bash-input>",
        "[Request interrupted by user]",
        "This session is being continued from a previous conversation that ran out of context.",
    ];
    let human = ["how do I implement authentication?", "", "   \n  "];
    for (turns, expected) in [(automated.as_slice(), true), (&human, false)] {
        for turn in turns {
            assert_eq!(is_automated(turn, false), expected, "{turn:?}");
            assert!(is_automated(turn, true), "{turn:?}");
        }
    }
    for marker in AUTOMATED_MARKERS {
        for turn in [
            format!("Explain {marker} in this log"),
            format!("`{marker}` is printed; why?"),
            format!("\"{marker}\" is printed; why?"),
            format!("```text\n{marker}\n```\nWhat does this mean?"),
        ] {
            assert!(!is_automated(&turn, false), "{turn:?}");
        }
    }
}
