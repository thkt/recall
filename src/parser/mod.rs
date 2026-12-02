mod claude;
mod codex;

pub use claude::parse_claude_session;
pub use codex::parse_codex_session;

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::date;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, clap::ValueEnum)]
pub enum Source {
    Claude,
    Codex,
}

impl Source {
    pub fn as_str(&self) -> &'static str {
        match self {
            Source::Claude => "claude",
            Source::Codex => "codex",
        }
    }

    pub fn from_db(s: &str) -> Option<Source> {
        match s {
            "claude" => Some(Source::Claude),
            "codex" => Some(Source::Codex),
            _ => None,
        }
    }
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }

    pub fn from_db(s: &str) -> Option<Role> {
        match s {
            "user" => Some(Role::User),
            "assistant" => Some(Role::Assistant),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SessionData {
    pub session_id: String,
    pub source: Source,
    pub file_path: String,
    pub project: String,
    pub slug: String,
    pub timestamp: Option<i64>,
}

pub struct Message {
    pub role: Role,
    pub text: String,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct SessionOrigin {
    automation_observed: bool,
    pub identity_conflict: bool,
    pub has_records: bool,
}

impl SessionOrigin {
    pub fn automated(&self) -> bool {
        self.automation_observed && !self.identity_conflict
    }
}

fn is_uuid(s: &str) -> bool {
    s.len() == 36
        && s.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_hexdigit(),
        })
}

pub struct ParseResult {
    pub metadata: SessionData,
    pub messages: Vec<Message>,
    pub scanned_files: Vec<String>,
    pub diagnostics: LineDiagnostics,
    pub origin: SessionOrigin,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LineDiagnostics {
    pub invalid_json_lines: i64,
    pub invalid_utf8_lines: i64,
    pub incomplete_tail_lines: i64,
}

impl LineDiagnostics {
    pub fn is_empty(self) -> bool {
        self == Self::default()
    }
}

const COMPRESSED_LOG_SUFFIX: &str = ".jsonl.zst";

pub(crate) fn is_session_log(path: &Path, source: Source) -> bool {
    path.extension().is_some_and(|ext| ext == "jsonl")
        || (source == Source::Codex && is_compressed_log(path))
}

pub(crate) fn is_compressed_log(path: &Path) -> bool {
    path.file_name().is_some_and(|name| {
        name.as_encoded_bytes()
            .ends_with(COMPRESSED_LOG_SUFFIX.as_bytes())
    })
}

fn session_log_reader(file: File, path: &Path) -> Result<Box<dyn Read>> {
    if !is_compressed_log(path) {
        return Ok(Box::new(file));
    }
    let decoder = zstd::stream::read::Decoder::new(file).context("Failed to start zstd decoder")?;
    Ok(Box::new(decoder))
}

pub(crate) fn parse_session_including_empty(
    path: &Path,
    source: Source,
) -> Result<Option<ParseResult>> {
    match source {
        Source::Claude => parse_claude_session(path),
        Source::Codex => parse_codex_session(path),
    }
}

pub(crate) struct ClassificationRead {
    pub session_id: String,
    pub origin: SessionOrigin,
    pub diagnostics: LineDiagnostics,
}

pub(crate) fn parse_classification(
    file: File,
    path: &Path,
    source: Source,
) -> Result<Option<ClassificationRead>> {
    let Some(session_id) = session_id_from_path(path) else {
        return Ok(None);
    };
    let reader = session_log_reader(file, path)?;
    let (session_id, origin, diagnostics) = match source {
        Source::Claude => {
            let mut log = claude::ClaudeOrigin::new(path, &session_id);
            let diagnostics = scan_jsonl_reader(reader, |entry| {
                log.observe(entry);
            })?;
            let origin = log.origin;
            (session_id, origin, diagnostics)
        }
        Source::Codex => {
            let mut log = codex::CodexLog::new(session_id);
            let diagnostics = scan_jsonl_reader(reader, |entry| {
                log.observe(entry);
            })?;
            (log.session_id, log.origin, diagnostics)
        }
    };
    Ok(Some(ClassificationRead {
        session_id,
        origin,
        diagnostics,
    }))
}

const PATH_TOOL_NAMES: &[&str] = &["Edit", "Write", "MultiEdit", "NotebookEdit"];

const MAX_SCANNED_PATH_LEN: usize = 4096;

fn tool_path(block: &Value) -> Option<&str> {
    let name = block["name"].as_str()?;
    if !PATH_TOOL_NAMES.contains(&name) {
        return None;
    }
    let input = &block["input"];
    input
        .get("file_path")
        .or_else(|| input.get("notebook_path"))
        .and_then(Value::as_str)
        .filter(|path| {
            !path.is_empty() && !path.contains(['\n', '\r']) && path.len() <= MAX_SCANNED_PATH_LEN
        })
}

fn strip_noise_tags(mut result: String) -> String {
    const NOISE_TAGS: &[(&str, &str)] = &[
        ("<command-name>", "</command-name>"),
        ("<local-command-caveat>", "</local-command-caveat>"),
        ("<system-reminder>", "</system-reminder>"),
    ];

    for (open, close) in NOISE_TAGS {
        while let Some(start) = result.find(open) {
            let Some(end_offset) = result[start..].find(close) else {
                break;
            };
            let end = start + end_offset + close.len();
            result.replace_range(start..end, "");
        }
    }
    result
}

fn extract_text(content: &Value, mut files: Option<&mut Vec<String>>) -> String {
    let raw = match content {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => {
            let mut text = String::new();
            for block in blocks {
                match block["type"].as_str() {
                    Some("text" | "input_text" | "output_text")
                        if let Some(part) = block["text"].as_str() =>
                    {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(part);
                    }
                    Some("tool_use")
                        if let Some(files) = files.as_deref_mut()
                            && let Some(path) = tool_path(block)
                            && !files.iter().any(|p| p == path) =>
                    {
                        files.push(path.to_owned());
                    }
                    _ => {}
                }
            }
            text
        }
        _ => return String::new(),
    };
    strip_noise_tags(raw)
}

pub(super) fn parse_jsonl_entries(
    path: &Path,
    mut process: impl FnMut(&Value) -> Option<Message>,
) -> Result<(Vec<Message>, LineDiagnostics)> {
    let file = File::open(path).context("Failed to open session file")?;
    let mut messages = Vec::new();
    let diagnostics = scan_jsonl_reader(session_log_reader(file, path)?, |entry| {
        if let Some(message) = process(entry) {
            messages.push(message);
        }
    })?;
    Ok((messages, diagnostics))
}

fn scan_jsonl_reader(log: impl Read, mut process: impl FnMut(&Value)) -> Result<LineDiagnostics> {
    use std::io::{BufRead, BufReader};
    use std::str;

    let mut reader = BufReader::new(log);
    let mut diagnostics = LineDiagnostics::default();
    let mut bytes = Vec::new();

    loop {
        bytes.clear();
        if reader
            .read_until(b'\n', &mut bytes)
            .context("Failed to read session file")?
            == 0
        {
            break;
        }
        let terminated = bytes.last() == Some(&b'\n');
        match str::from_utf8(&bytes) {
            Err(e) if !terminated && e.error_len().is_none() => {
                diagnostics.incomplete_tail_lines += 1;
            }
            Err(_) => diagnostics.invalid_utf8_lines += 1,
            Ok(raw) => {
                let line = raw.trim();
                if line.is_empty() {
                    continue;
                }
                match serde_json::from_str(line) {
                    Ok(entry) => process(&entry),
                    Err(e) if !terminated && e.is_eof() => diagnostics.incomplete_tail_lines += 1,
                    Err(_) => diagnostics.invalid_json_lines += 1,
                }
            }
        }
    }

    Ok(diagnostics)
}

pub(super) fn session_id_from_path(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let stem = match name.strip_suffix(COMPRESSED_LOG_SUFFIX) {
        Some(stem) => stem,
        None => path.file_stem()?.to_str()?,
    };
    if stem.is_empty() {
        return None;
    }
    Some(stem.to_owned())
}

fn read_first_string(field: &mut String, record: &Value, key: &str) {
    if field.is_empty()
        && let Some(text) = record.get(key).and_then(Value::as_str)
    {
        text.clone_into(field);
    }
}

fn update_earliest(earliest: &mut Option<i64>, entry: &Value) {
    if let Some(ts) = entry
        .get("timestamp")
        .and_then(Value::as_str)
        .and_then(date::parse_iso_timestamp)
    {
        *earliest = Some(earliest.map_or(ts, |prev| prev.min(ts)));
    }
}

#[cfg(test)]
mod tests;
