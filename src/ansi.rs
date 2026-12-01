use std::borrow::Cow;

pub fn strip_control_chars(s: &str) -> Cow<'_, str> {
    if s.chars().all(|c| !c.is_control() || c == '\n') {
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
mod tests;
