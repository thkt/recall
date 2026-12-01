use super::*;

#[test]
fn clean_text_including_newlines_is_borrowed() {
    for input in ["", "normal text", "line1\nline2", "日本語"] {
        assert!(matches!(strip_control_chars(input), Cow::Borrowed(s) if s == input));
    }
}

#[test]
fn controls_and_escape_sequences_preserve_the_surrounding_text() {
    for (input, expected) in [
        ("foo\tbar", "foo bar"),
        ("a\t\tb", "a  b"),
        ("foo\rbar", "foobar"),
        ("a\x1bb", "ab"),
        ("a\u{1}b\u{7f}c\u{85}d\ne", "abcd\ne"),
        ("hello \x1b[31mred\x1b[0m world", "hello red world"),
        (
            "\x1b[200~こんにちは。テストです\x1b[201~",
            "こんにちは。テストです",
        ),
        ("a \x1b[2~123 456 done", "a 123 456 done"),
        ("\x1b[3こんにちは", "こんにちは"),
        ("before\x1b[31\nafter", "before\nafter"),
        ("before\x1b[31", "before"),
        ("before\x1b]0;title\x07after", "beforeafter"),
        ("before\x1b]0;title\x1b\\after", "beforeafter"),
        ("before\x1b]0;title\nafter", "before\nafter"),
        ("before\x1b]0;title", "before"),
        ("\x1b]a\x1b\x1b\\after", "after"),
        ("\x1b[31\x1b]title\x07after", "after"),
    ] {
        assert_eq!(strip_control_chars(input), expected, "input {input:?}");
    }
}
