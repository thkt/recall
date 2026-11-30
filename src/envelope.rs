use std::borrow::Cow;

use serde::{Serialize, Serializer};

use crate::ansi;

#[derive(Debug)]
pub(crate) struct CommandOutput {
    pub markdown: String,
    pub data: serde_json::Value,
    pub degraded: bool,
    pub notes: Vec<Note>,
}

#[derive(Debug)]
pub(crate) struct Note {
    pub text: String,
    pub shown: bool,
}

impl Note {
    pub(crate) fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            shown: false,
        }
    }

    pub(crate) fn shown(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            shown: true,
        }
    }
}

impl CommandOutput {
    pub(crate) fn ok(markdown: String, data: serde_json::Value) -> Self {
        Self {
            markdown,
            data,
            degraded: false,
            notes: Vec::new(),
        }
    }

    pub(crate) fn with_notes(
        markdown: String,
        data: serde_json::Value,
        degraded: bool,
        notes: Vec<Note>,
    ) -> Self {
        Self {
            markdown,
            data,
            degraded,
            notes,
        }
    }
}

#[derive(Serialize)]
struct SuccessEnvelope<'a> {
    data: StringValuesStripped<'a>,
    degraded: bool,
    notes: Vec<Cow<'a, str>>,
}

struct StringValuesStripped<'a>(&'a serde_json::Value);

impl Serialize for StringValuesStripped<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            serde_json::Value::String(s) => serializer.serialize_str(&ansi::strip_control_chars(s)),
            serde_json::Value::Array(items) => {
                serializer.collect_seq(items.iter().map(StringValuesStripped))
            }
            serde_json::Value::Object(map) => serializer.collect_map(
                map.iter()
                    .map(|(key, value)| (key, StringValuesStripped(value))),
            ),
            other => other.serialize(serializer),
        }
    }
}

pub(crate) fn render_json_success(out: &CommandOutput) -> String {
    let env = SuccessEnvelope {
        data: StringValuesStripped(&out.data),
        degraded: out.degraded,
        notes: out
            .notes
            .iter()
            .map(|note| ansi::strip_control_chars(&note.text))
            .collect(),
    };
    serde_json::to_string(&env).expect("SuccessEnvelope is always serializable")
}

#[cfg(test)]
mod tests;
