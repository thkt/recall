mod claude;
mod codex;

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::{fmt, mem};

use anyhow::{Context, Result};
use itertools::Either;
use serde_json::Value;

use crate::date;

macro_rules! stored_enum {
    ($(#[$attr:meta])* $name:ident { $($variant:ident => $label:literal),+ $(,)? }) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
        $(#[$attr])*
        pub enum $name { $(#[serde(rename = $label)] $variant),+ }

        impl $name {
            pub fn as_str(&self) -> &'static str {
                match self { $(Self::$variant => $label),+ }
            }

            pub fn from_db(text: &str) -> Option<Self> {
                match text { $($label => Some(Self::$variant),)+ _ => None }
            }
        }
    };
}

stored_enum! {
    #[derive(PartialOrd, Ord, Hash, clap::ValueEnum)]
    Source { Claude => "claude", Codex => "codex" }
}
stored_enum! { Role { User => "user", Assistant => "assistant" } }

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(test, derive(PartialEq))]
pub struct SessionData {
    pub session_id: String,
    #[serde(skip)]
    pub file_path: String,
    pub project: String,
    pub slug: String,
    pub source: Source,
    pub timestamp: Option<i64>,
}

#[derive(serde::Serialize, serde::Deserialize, PartialEq)]
pub struct Message {
    pub role: Role,
    pub text: String,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct SessionOrigin {
    pub(crate) automation_observed: bool,
    pub identity_conflict: bool,
    pub has_records: bool,
}

impl SessionOrigin {
    pub fn automated(&self) -> bool {
        self.automation_observed && !self.identity_conflict
    }
}

pub(crate) fn parent_session_id(path: &str) -> Option<&str> {
    let (prefix, _) = path.split_once("/subagents/")?;
    prefix.rsplit('/').next().filter(|id| !id.is_empty())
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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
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

fn codex_rollout_variant(path: &Path, session_id: &str) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let stem = name
        .strip_suffix(COMPRESSED_LOG_SUFFIX)
        .or_else(|| name.strip_suffix(".jsonl"))?;
    let (base, extra) = stem.rsplit_once('_')?;
    let prefix = base.strip_suffix(session_id)?;
    if !prefix.starts_with("rollout-")
        || !prefix.ends_with('-')
        || !is_uuid(extra)
        || !is_uuid(session_id)
    {
        return None;
    }
    Some(format!("{session_id}_{extra}"))
}

pub(crate) fn parse_log(
    path: &Path,
    source: Source,
    classification_file: Option<File>,
) -> Result<Option<ParseResult>> {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return Ok(None);
    };
    let compressed = name.strip_suffix(COMPRESSED_LOG_SUFFIX);
    let Some(id) = compressed
        .or_else(|| path.file_stem()?.to_str())
        .filter(|stem| !stem.is_empty())
    else {
        return Ok(None);
    };
    let indexing = classification_file.is_none();
    let file = match classification_file {
        Some(file) => file,
        None => File::open(path).context("Failed to open session file")?,
    };
    let reader = if compressed.is_some() {
        Either::Left(
            zstd::stream::read::Decoder::new(file).context("Failed to start zstd decoder")?,
        )
    } else {
        Either::Right(file)
    };
    let mut session = ParseResult {
        metadata: SessionData {
            session_id: id.to_owned(),
            source,
            file_path: if indexing {
                path.to_string_lossy().into_owned()
            } else {
                String::new()
            },
            project: String::new(),
            slug: String::new(),
            timestamp: None,
        },
        messages: Vec::new(),
        scanned_files: Vec::new(),
        diagnostics: LineDiagnostics::default(),
        origin: SessionOrigin::default(),
    };
    session.diagnostics = match source {
        Source::Claude => scan_jsonl_reader(reader, claude::observe(path, &mut session, indexing)),
        Source::Codex => {
            if indexing {
                session.metadata.slug = codex::filename_slug(&session.metadata.file_path, id);
            }
            scan_jsonl_reader(reader, codex::observe(&mut session, indexing))
        }
    }?;
    let meta = &mut session.metadata;
    if source == Source::Codex
        && let Some(variant) = codex_rollout_variant(path, &meta.session_id)
    {
        meta.session_id = variant;
    }
    if indexing && meta.slug.is_empty() {
        let width = match source {
            Source::Claude => 12,
            Source::Codex => 8,
        };
        meta.slug = meta.session_id.chars().take(width).collect();
    }
    Ok(Some(session))
}

const MAX_SCANNED_PATH_LEN: usize = 4096;

fn tool_path(block: &Value) -> Option<&str> {
    let name = block["name"].as_str()?;
    if !matches!(name, "Edit" | "Write" | "MultiEdit" | "NotebookEdit") {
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

    if !result.contains('<') {
        return result;
    }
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

impl ParseResult {
    fn observe_turn(&mut self, role: Role, entry: &mut Value, indexing: bool) {
        self.origin.has_records = true;
        if !indexing {
            return;
        }
        let codex = self.metadata.source == Source::Codex;
        let key = if codex { "payload" } else { "message" };
        let raw = match entry.get_mut(key).and_then(|m| m.get_mut("content")) {
            Some(Value::String(s)) => mem::take(s),
            Some(Value::Array(blocks)) => blocks
                .iter_mut()
                .filter_map(|block| match block["type"].as_str() {
                    Some("text" | "input_text" | "output_text") => match block.get_mut("text") {
                        Some(Value::String(text)) => Some(mem::take(text)),
                        _ => None,
                    },
                    Some("tool_use") if !codex => {
                        if let Some(path) = tool_path(block)
                            && !self.scanned_files.iter().any(|p| p == path)
                        {
                            self.scanned_files.push(path.to_owned());
                        }
                        None
                    }
                    _ => None,
                })
                .skip_while(String::is_empty)
                .reduce(|mut text, part| {
                    text.push('\n');
                    text.push_str(&part);
                    text
                })
                .unwrap_or_default(),
            _ => return,
        };
        let text = strip_noise_tags(raw);
        if !text.is_empty() && !(codex && codex::SKIP_MARKERS.iter().any(|p| text.starts_with(p))) {
            self.messages.push(Message { role, text });
        }
    }
}

fn scan_jsonl_reader(
    log: impl Read,
    mut process: impl FnMut(&mut Value),
) -> Result<LineDiagnostics> {
    use std::io::{BufRead, BufReader};
    use std::str;

    let mut reader = BufReader::new(log);
    let mut diagnostics = LineDiagnostics::default();
    let mut bytes = Vec::new();

    while reader
        .read_until(b'\n', &mut bytes)
        .context("Failed to read session file")?
        != 0
    {
        let terminated = bytes.last() == Some(&b'\n');
        match str::from_utf8(&bytes).map(str::trim) {
            Err(e) if !terminated && e.error_len().is_none() => {
                diagnostics.incomplete_tail_lines += 1;
            }
            Err(_) => diagnostics.invalid_utf8_lines += 1,
            Ok("") => {}
            Ok(line) => match serde_json::from_str(line) {
                Ok(mut entry) => process(&mut entry),
                Err(e) if !terminated && e.is_eof() => diagnostics.incomplete_tail_lines += 1,
                Err(_) => diagnostics.invalid_json_lines += 1,
            },
        }
        bytes.clear();
    }

    Ok(diagnostics)
}

fn read_first_string(field: &mut String, record: &Value, key: &str) {
    if field.is_empty()
        && let Some(text) = record[key].as_str()
    {
        text.clone_into(field);
    }
}

fn update_earliest(earliest: &mut Option<i64>, entry: &Value) {
    if let Some(ts) = entry["timestamp"]
        .as_str()
        .and_then(date::parse_iso_timestamp)
    {
        *earliest = Some(earliest.map_or(ts, |prev| prev.min(ts)));
    }
}

#[cfg(test)]
mod tests;
