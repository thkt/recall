use std::borrow::Cow;

pub fn strip_control_chars(s: &str) -> Cow<'_, str> {
    let clean = if s.is_ascii() {
        s.bytes().fold(true, |clean, byte| {
            clean & (!byte.is_ascii_control() || byte == b'\n')
        })
    } else {
        s.chars().all(|c| !c.is_control() || c == '\n')
    };
    if clean {
        return Cow::Borrowed(s);
    }
    enum State {
        Text,
        Escape,
        Csi,
        Osc,
        OscEscape,
    }
    use State::{Csi, Escape, Osc, OscEscape, Text};

    let mut out = String::with_capacity(s.len());
    let mut state = Text;
    for c in s.chars() {
        state = match (state, c) {
            (Escape, '[') => Csi,
            (Escape, ']') => Osc,
            (Csi, ' '..='?') => Csi,
            (Csi, '@'..='~') | (OscEscape, '\\') | (Osc | OscEscape, '\x07') => Text,
            (Osc | OscEscape, '\x1b') => OscEscape,
            (Osc | OscEscape, c) if c != '\n' => Osc,
            (_, '\x1b') => Escape,
            _ => {
                if c == '\t' {
                    out.push(' ');
                } else if !c.is_control() || c == '\n' {
                    out.push(c);
                }
                Text
            }
        };
    }
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_text_including_newlines_is_borrowed() {
        for input in ["", "normal text", "line1\nline2", "日本語"] {
            assert!(matches!(strip_control_chars(input), Cow::Borrowed(s) if s == input));
        }
    }

    #[test]
    fn ascii_and_mixed_text_keep_the_same_whitespace_and_control_rules() {
        for prefix in ["a".repeat(128), "日本語".repeat(32)] {
            for byte in 0..=127u8 {
                let input = format!("{prefix}{}", char::from(byte));
                let expected = match byte {
                    b'\t' => format!("{prefix} "),
                    b'\n' | b' '..=b'~' => input.clone(),
                    _ => prefix.clone(),
                };
                let clean = strip_control_chars(&input);
                assert_eq!(clean, expected);
                assert_eq!(matches!(clean, Cow::Borrowed(_)), input == expected);
            }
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
}
