use serde::{Serialize, Serializer};

use crate::ansi;

#[derive(Debug, Serialize)]
pub(crate) struct CommandOutput {
    #[serde(skip)]
    pub markdown: String,
    #[serde(serialize_with = "serialize_data")]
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
            shown: true,
            ..Self::new(text)
        }
    }
}

impl CommandOutput {
    #[must_use]
    pub(crate) fn with_degraded_note(mut self, note: Option<Note>) -> Self {
        if let Some(note) = note {
            self.degraded = true;
            self.notes.push(note);
        }
        self
    }

    pub(crate) fn ok(markdown: String, data: serde_json::Value) -> Self {
        Self::with_warnings(markdown, data, Vec::new())
    }

    pub(crate) fn with_warnings(
        markdown: String,
        data: serde_json::Value,
        notes: Vec<Note>,
    ) -> Self {
        Self {
            markdown,
            data,
            degraded: !notes.is_empty(),
            notes,
        }
    }
}

impl Serialize for Note {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&ansi::strip_control_chars(&self.text))
    }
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
