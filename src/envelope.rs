use serde::{Serialize, Serializer};

use crate::{ansi, commands::show::Conversation};

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum Data {
    Json(#[serde(serialize_with = "serialize_data")] serde_json::Value),
    Conversation(Conversation),
}

#[derive(Debug, Serialize)]
pub(crate) struct CommandOutput {
    pub data: Data,
    pub degraded: bool,
    #[serde(serialize_with = "serialize_notes")]
    pub notes: Vec<String>,
}

impl CommandOutput {
    pub(crate) fn conversation(conversation: Conversation) -> Self {
        Self {
            data: Data::Conversation(conversation),
            degraded: false,
            notes: Vec::new(),
        }
    }

    #[must_use]
    pub(crate) fn with_degraded_note(mut self, note: Option<String>) -> Self {
        if let Some(note) = note {
            self.degraded = true;
            self.notes.push(note);
        }
        self
    }

    pub(crate) fn ok(data: serde_json::Value) -> Self {
        Self::with_warnings(data, Vec::new())
    }

    pub(crate) fn with_warnings(data: serde_json::Value, notes: Vec<String>) -> Self {
        Self {
            data: Data::Json(data),
            degraded: !notes.is_empty(),
            notes,
        }
    }
}

pub(crate) fn serialize_notes<S: Serializer>(
    notes: &[String],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(notes.iter().map(|note| ansi::strip_control_chars(note)))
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
