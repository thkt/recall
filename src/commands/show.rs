use crate::{
    ansi, commands::ReadIndex, date::format_timestamp, envelope::CommandOutput, error::RecallError,
};
use anyhow::Result;
use read::Content;
use rusqlite::Connection;
use std::fmt::Write;
use std::path::Path;
use std::{borrow::Cow, collections::VecDeque, ops::RangeInclusive};

mod read;

pub(crate) const DEFAULT_WINDOW: i64 = 5;
const MAX_MSG_CHARS: usize = 4000;

fn message_body(mut text: String, clip: bool) -> String {
    if let Cow::Owned(clean) = ansi::strip_control_chars(&text) {
        text = clean;
    }
    if clip && let Some((end, _)) = text.char_indices().nth(MAX_MSG_CHARS) {
        text.truncate(end);
        text.push('…');
    }
    text
}

fn render_messages(
    conn: &Connection,
    session_id: &str,
    bounds: Option<&RangeInclusive<i64>>,
    radius: usize,
    markdown: &mut String,
) -> Result<serde_json::Value> {
    let (columns, [rowid, role, text]) = if bounds.is_some() {
        ("rowid, role, text", [0, 1, 2])
    } else {
        ("role, text, rowid", [2, 0, 1])
    };
    let mut stmt = conn.prepare(&format!(
        "SELECT {columns} FROM messages WHERE session_id = ?1 ORDER BY rowid"
    ))?;
    let mut rows = stmt.query([session_id])?;
    let mut messages = Vec::new();
    let mut preceding = VecDeque::new();
    let mut remaining = 0;
    while let Some(record) = rows.next()? {
        let row: (i64, String, String) = (record.get(rowid)?, record.get(role)?, record.get(text)?);
        if let Some(bounds) = bounds {
            if row.0 < *bounds.start() {
                preceding.push_back(row);
                if preceding.len() > radius {
                    preceding.pop_front();
                }
                continue;
            }
            if bounds.contains(&row.0) {
                remaining = radius;
            } else if remaining == 0 {
                continue;
            } else {
                remaining -= 1;
            }
        }
        for (id, role, text) in preceding.drain(..).chain([row]) {
            let inside = bounds.map(|range| range.contains(&id));
            let marker = if inside == Some(true) { " (chunk)" } else { "" };
            let body = message_body(text, inside.is_some());
            writeln!(markdown, "## [{role}]{marker}\n{body}\n")?;
            let mut message = serde_json::Value::from_iter([("role", role), ("text", body)]);
            if let Some(inside) = inside {
                message["rowid"] = id.into();
                message["in_chunk"] = inside.into();
            }
            messages.push(message);
        }
    }
    Ok(messages.into())
}

fn show(
    conn: &Connection,
    prefix: &str,
    chunk: Option<i64>,
    window: i64,
    verbose: bool,
) -> Result<CommandOutput> {
    let radius = window.clamp(0, 50) as usize;
    let session = read::resolve_session(conn, prefix)?;
    let content = read::content(conn, &session.session_id, chunk)?;
    let session_id = ansi::strip_control_chars(&session.session_id);
    let mut markdown = format!(
        "# {}\n- session_id: {session_id}\n- date: {}\n- project: {}\n- source: {}\n",
        ansi::strip_control_chars(&session.slug),
        format_timestamp(session.timestamp),
        ansi::strip_control_chars(&session.project),
        session.source
    );
    let mut data = serde_json::json!(session);
    if let Some(id) = chunk {
        writeln!(markdown, "- chunk: {id}")?;
        data["chunk"] = id.into();
    }
    if let Content::Messages(Some(_)) = &content {
        writeln!(markdown, "- window: {radius}")?;
        data["window"] = radius.into();
    }
    if verbose {
        writeln!(
            markdown,
            "- file: {}",
            ansi::strip_control_chars(&session.file_path)
        )?;
    }
    markdown.push('\n');
    match content {
        Content::Legacy(content) => {
            let hint = format!(
                "This chunk predates message-range tracking; run `recall show {session_id}` for the full conversation."
            );
            let body = message_body(content, true);
            writeln!(markdown, "{body}\n\n{hint}")?;
            data["content"] = body.into();
            data["next_step"] = hint.into();
            data["windowed"] = false.into();
        }
        Content::Messages(bounds) => {
            data["messages"] = render_messages(
                conn,
                &session.session_id,
                bounds.as_ref(),
                radius,
                &mut markdown,
            )?;
        }
    }
    Ok(CommandOutput::ok(markdown, data))
}

pub(crate) fn run_show(
    session_id: &str,
    verbose: bool,
    chunk: Option<i64>,
    window: i64,
    path: &Path,
) -> Result<CommandOutput> {
    const MISSING: &str = "Database not found. Run `recall index` first.";
    if !path.exists() {
        return Err(RecallError::Usage(MISSING.to_owned()).into());
    }

    let index = ReadIndex::open(path)?;
    let shown = if index.is_never_indexed()? {
        Err(RecallError::Usage(MISSING.to_owned()).into())
    } else {
        show(&index.conn, session_id, chunk, window, verbose)
    };
    let out = shown.map_err(|error| index.fail(error))?;
    Ok(out.with_degraded_note(index.stale_note))
}

#[cfg(test)]
mod tests;
