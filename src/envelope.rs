use serde::{Serialize, Serializer};

use crate::ansi;

#[derive(Debug, Serialize)]
pub(crate) struct CommandOutput {
    #[serde(skip)]
    pub markdown: String,
    #[serde(serialize_with = "serialize_data")]
    pub data: serde_json::Value,
    pub degraded: bool,
    #[serde(serialize_with = "serialize_notes")]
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
            shown: true,
            ..Self::new(text)
        }
    }
}

impl CommandOutput {
    pub(crate) fn ok(markdown: String, data: serde_json::Value) -> Self {
        Self::with_notes(markdown, data, false, Vec::new())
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

fn serialize_notes<S: Serializer>(notes: &[Note], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(
        notes
            .iter()
            .map(|note| ansi::strip_control_chars(&note.text)),
    )
}

fn serialize_data<S: Serializer>(
    data: &serde_json::Value,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct StringValuesStripped<'a>(
        #[serde(serialize_with = "serialize_data")] &'a serde_json::Value,
    );

    match data {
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

pub(crate) fn render_json_success(out: &CommandOutput) -> String {
    serde_json::to_string(out).expect("CommandOutput is always serializable")
}
