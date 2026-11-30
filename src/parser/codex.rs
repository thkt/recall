use std::path::Path;

use anyhow::Result;
use serde_json::Value;

use super::{SessionOrigin, is_uuid};
use crate::date::days_from_civil;

use super::{
    Message, ParseResult, Role, SessionData, Source, extract_text, parse_iso_timestamp,
    parse_jsonl_entries, session_id_from_path, update_earliest,
};

const CODEX_SKIP_MARKERS: &[&str] = &[
    "<user_instructions>",
    "<environment_context>",
    "<permissions instructions>",
    "# AGENTS.md instructions",
];

fn codex_automated(payload: &Value) -> bool {
    if matches!(
        payload.get("thread_source").and_then(Value::as_str),
        Some("subagent" | "guardian_review" | "memory_consolidation")
    ) {
        return true;
    }
    let Some(source) = payload.get("source").and_then(Value::as_object) else {
        return false;
    };
    if source.len() != 1 {
        return false;
    }
    if matches!(
        source.get("internal").and_then(Value::as_str),
        Some("guardian" | "memory_consolidation")
    ) {
        return true;
    }
    match source.get("subagent") {
        Some(Value::String(kind)) => {
            matches!(kind.as_str(), "review" | "compact" | "memory_consolidation")
        }
        Some(Value::Object(kind)) if kind.len() == 1 => {
            if kind.get("other").and_then(Value::as_str) == Some("guardian") {
                return true;
            }
            let Some(spawn) = kind.get("thread_spawn").and_then(Value::as_object) else {
                return false;
            };
            spawn
                .get("parent_thread_id")
                .and_then(Value::as_str)
                .is_some_and(is_uuid)
                && spawn
                    .get("depth")
                    .and_then(Value::as_i64)
                    .is_some_and(|n| i32::try_from(n).is_ok())
        }
        _ => false,
    }
}

pub(super) enum CodexEntry<'a> {
    Metadata(Option<&'a str>),
    Message(Role, Option<&'a Value>),
}

pub(super) struct CodexLog {
    pub(super) session_id: String,
    pub(super) origin: SessionOrigin,
    saw_metadata_id: bool,
}

impl CodexLog {
    pub(super) fn new(session_id: String) -> Self {
        Self {
            session_id,
            origin: SessionOrigin::default(),
            saw_metadata_id: false,
        }
    }

    pub(super) fn observe<'a>(&mut self, entry: &'a Value) -> Option<CodexEntry<'a>> {
        let payload = entry.get("payload")?;
        match entry.get("type")?.as_str()? {
            "session_meta" => {
                if let Some(id) = payload
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                {
                    let provisional = self.session_id.starts_with("rollout-");
                    if self.saw_metadata_id || !provisional {
                        self.origin.identity_conflict |= id != self.session_id;
                    }
                    if provisional {
                        id.clone_into(&mut self.session_id);
                    }
                    self.saw_metadata_id = true;
                    self.origin.has_records = true;
                    self.origin.automation_observed |= codex_automated(payload);
                }
                Some(CodexEntry::Metadata(
                    payload
                        .get("cwd")
                        .and_then(Value::as_str)
                        .filter(|cwd| !cwd.is_empty()),
                ))
            }
            "response_item" => {
                let role = Role::from_db(payload.get("role")?.as_str()?)?;
                self.origin.has_records = true;
                Some(CodexEntry::Message(role, payload.get("content")))
            }
            _ => None,
        }
    }
}

pub fn parse_codex_session(path: &Path) -> Result<Option<ParseResult>> {
    let Some(initial_session_id) = session_id_from_path(path) else {
        return Ok(None);
    };

    let path_str = path.to_string_lossy();
    let date_slug = extract_date_from_path(&path_str);
    let uuid_short = extract_uuid_short(&initial_session_id);

    let mut log = CodexLog::new(initial_session_id);
    let mut project = String::new();
    let mut earliest_ts = None;

    let (messages, diagnostics) = parse_jsonl_entries(path, |entry| {
        if let Some(ts) = entry.get("timestamp").and_then(parse_iso_timestamp) {
            update_earliest(&mut earliest_ts, ts);
        }
        match log.observe(entry)? {
            CodexEntry::Metadata(cwd) => {
                if project.is_empty()
                    && let Some(cwd) = cwd
                {
                    project = cwd.to_owned();
                }
                None
            }
            CodexEntry::Message(role, content) => {
                let text = extract_text(content);
                if text.is_empty() || CODEX_SKIP_MARKERS.iter().any(|m| text.starts_with(m)) {
                    None
                } else {
                    Some(Message { role, text })
                }
            }
        }
    })?;

    let CodexLog {
        session_id, origin, ..
    } = log;

    let slug = match (&date_slug, &uuid_short) {
        (Some(d), Some(u)) => format!("{d}-{u}"),
        (Some(d), None) => d.clone(),
        (None, Some(u)) => u.clone(),
        (None, None) => session_id.chars().take(8).collect(),
    };

    Ok(Some(ParseResult {
        metadata: SessionData {
            session_id,
            source: Source::Codex,
            file_path: path_str.into_owned(),
            project,
            slug,
            timestamp: earliest_ts,
        },
        messages,
        scanned_files: Vec::new(),
        diagnostics,
        origin,
    }))
}

fn extract_date_from_path(path: &str) -> Option<String> {
    let segments: Vec<&str> = path.split('/').collect();
    for window in segments.windows(4) {
        if window[0] == "sessions"
            && window[1].len() == 4
            && window[1].chars().all(|c| c.is_ascii_digit())
            && window[2].len() == 2
            && window[3].len() == 2
        {
            return Some(format!("{}-{}-{}", window[1], window[2], window[3]));
        }
    }
    date_from_rollout_name(path)
}

fn date_from_rollout_name(path: &str) -> Option<String> {
    let name = path.rsplit('/').next()?;
    let date = name.strip_prefix("rollout-")?.get(..10)?;
    let is_shaped = date.bytes().enumerate().all(|(i, b)| match i {
        4 | 7 => b == b'-',
        _ => b.is_ascii_digit(),
    });
    let is_date = is_shaped
        && days_from_civil(
            date[..4].parse().ok()?,
            date[5..7].parse().ok()?,
            date[8..].parse().ok()?,
        )
        .is_some();
    is_date.then(|| date.to_owned())
}

fn extract_uuid_short(filename: &str) -> Option<String> {
    let parts: Vec<&str> = filename.split('-').collect();
    for window in parts.windows(5) {
        if window[0].len() == 8
            && window[1].len() == 4
            && window[2].len() == 4
            && window[3].len() == 4
            && window[4].len() >= 12
            && window[0].chars().all(|c| c.is_ascii_hexdigit())
            && window[1].chars().all(|c| c.is_ascii_hexdigit())
        {
            return Some(window[0].to_owned());
        }
    }
    None
}

#[cfg(test)]
mod tests;
