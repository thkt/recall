use std::path::Path;

use anyhow::Result;
use serde_json::Value;

use super::{
    Message, ParseResult, Role, SessionData, SessionOrigin, Source, extract_text,
    extract_tool_use_path, is_uuid, parse_iso_timestamp, parse_jsonl_entries, session_id_from_path,
    update_earliest,
};

fn subagent_parent(path: &Path) -> Option<&str> {
    if path.extension()? != "jsonl"
        || path
            .file_stem()?
            .to_str()?
            .strip_prefix("agent-")?
            .is_empty()
    {
        return None;
    }
    let dir = path.parent()?;
    if dir.file_name()? != "subagents" {
        return None;
    }
    let parent = dir.parent()?.file_name()?.to_str()?;
    is_uuid(parent).then_some(parent)
}

pub(super) struct ClaudeEntry {
    role: Option<Role>,
    is_meta: bool,
}

pub(super) struct ClaudeOrigin<'a> {
    session_id: &'a str,
    parent: Option<&'a str>,
    pub(super) origin: SessionOrigin,
}

impl<'a> ClaudeOrigin<'a> {
    pub fn new(path: &'a Path, session_id: &'a str) -> Self {
        let parent = subagent_parent(path);
        Self {
            session_id,
            parent,
            origin: SessionOrigin {
                automation_observed: parent.is_some(),
                ..Default::default()
            },
        }
    }

    pub(super) fn observe(&mut self, entry: &Value) -> ClaudeEntry {
        let role = entry
            .get("type")
            .and_then(Value::as_str)
            .and_then(Role::from_db);
        let is_meta = entry.get("isMeta").and_then(Value::as_bool) == Some(true);
        if role.is_some() {
            if !is_meta {
                self.origin.has_records = true;
                self.origin.automation_observed |=
                    entry.get("isSidechain").and_then(Value::as_bool) == Some(true);
            }
            if let Some(id) = entry.get("sessionId").and_then(Value::as_str) {
                self.origin.identity_conflict |= id != self.session_id && Some(id) != self.parent;
            }
        }
        ClaudeEntry { role, is_meta }
    }
}

pub fn parse_claude_session(path: &Path) -> Result<Option<ParseResult>> {
    let Some(session_id) = session_id_from_path(path) else {
        return Ok(None);
    };

    let mut log = ClaudeOrigin::new(path, &session_id);
    let mut project = String::new();
    let mut slug = String::new();
    let mut earliest_ts = None;
    let mut scanned_files = Vec::new();

    let (messages, diagnostics) = parse_jsonl_entries(path, |entry| {
        let header = log.observe(entry);
        if header.is_meta {
            return None;
        }
        if project.is_empty()
            && let Some(cwd) = entry.get("cwd").and_then(Value::as_str)
        {
            project = cwd.to_owned();
        }
        if slug.is_empty()
            && let Some(value) = entry.get("slug").and_then(Value::as_str)
        {
            slug = value.to_owned();
        }
        if let Some(ts) = entry.get("timestamp").and_then(parse_iso_timestamp) {
            update_earliest(&mut earliest_ts, ts);
        }
        let role = header.role?;
        let content = entry
            .get("message")
            .and_then(|message| message.get("content"));
        if let Some(Value::Array(blocks)) = content {
            for block in blocks {
                if let Some(path) = extract_tool_use_path(block)
                    && !scanned_files.iter().any(|p| p == path)
                {
                    scanned_files.push(path.to_owned());
                }
            }
        }
        let text = extract_text(content);
        (!text.is_empty()).then_some(Message { role, text })
    })?;
    let origin = log.origin;

    if slug.is_empty() {
        slug = session_id.chars().take(12).collect();
    }

    Ok(Some(ParseResult {
        metadata: SessionData {
            session_id,
            source: Source::Claude,
            file_path: path.to_string_lossy().to_string(),
            project,
            slug,
            timestamp: earliest_ts,
        },
        messages,
        scanned_files,
        diagnostics,
        origin,
    }))
}

#[cfg(test)]
mod tests;
