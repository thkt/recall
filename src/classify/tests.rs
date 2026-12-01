use super::*;

#[test]
fn stored_markers_classify_only_the_first_turn_prefix_and_origin_always_wins() {
    use SessionType::{Automated, Interactive};
    for (turn, without_origin) in [
        (
            "\n            <command-message>clear</command-message>",
            Automated,
        ),
        ("<user_action>\n  <context>review</context>", Automated),
        (
            "<local-command-stdout>Goodbye!</local-command-stdout>",
            Automated,
        ),
        ("<local-command-caveat>read me", Automated),
        ("<bash-input>git push</bash-input>", Automated),
        ("[Request interrupted by user]", Automated),
        (
            "This session is being continued from a previous conversation that ran out of context.",
            Automated,
        ),
        ("how do I implement authentication?", Interactive),
        ("", Interactive),
        ("   \n  ", Interactive),
    ] {
        assert_eq!(classify_session(turn, false), without_origin, "{turn:?}");
        assert_eq!(classify_session(turn, true), Automated, "{turn:?}");
    }
}

#[test]
fn quoted_and_mid_sentence_markers_do_not_hide_human_turns() {
    for marker in AUTOMATED_MARKERS {
        for turn in [
            format!("Explain {marker} in this log"),
            format!("`{marker}` is printed; why?"),
            format!("\"{marker}\" is printed; why?"),
            format!("```text\n{marker}\n```\nWhat does this mean?"),
        ] {
            assert_eq!(classify_session(&turn, false), SessionType::Interactive);
        }
    }
}
