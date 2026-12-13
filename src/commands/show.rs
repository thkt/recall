use crate::db::turn_digest;
use crate::{
    ansi, commands::ReadIndex, date::format_timestamp, envelope::CommandOutput, error::RecallError,
};
use anyhow::Result;
use rusqlite::Connection;
use std::fmt::Write;
use std::path::Path;
use std::{borrow::Cow, ops::RangeInclusive};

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

struct Window {
    bounds: RangeInclusive<i64>,
    radius: i64,
}

fn render_messages(
    conn: &Connection,
    session_id: &str,
    window: Option<&Window>,
    markdown: &mut String,
) -> Result<serde_json::Value> {
    let (lo, hi, radius) = window.map_or((i64::MIN, i64::MAX, 0), |w| {
        (*w.bounds.start(), *w.bounds.end(), w.radius)
    });
    let mut stmt = conn.prepare(
        "WITH preceding AS (
            SELECT rowid AS id FROM messages WHERE session_id = ?1 AND rowid < ?2
            ORDER BY rowid DESC LIMIT ?4
         ), following AS (
            SELECT rowid AS id FROM messages WHERE session_id = ?1 AND rowid > ?3
            ORDER BY rowid LIMIT ?4
         )
         SELECT rowid, role, text FROM messages
         WHERE session_id = ?1 AND rowid BETWEEN ?2 AND ?3
         UNION ALL
         SELECT rowid, role, text FROM messages
         WHERE rowid IN (SELECT id FROM preceding UNION ALL SELECT id FROM following)
         ORDER BY rowid",
    )?;
    let mut rows = stmt.query(rusqlite::params![session_id, lo, hi, radius])?;
    let mut messages = Vec::new();
    while let Some(record) = rows.next()? {
        let (id, role, text): (i64, String, String) = record.try_into()?;
        let inside = window.map(|w| w.bounds.contains(&id));
        let marker = if inside == Some(true) { " (chunk)" } else { "" };
        let body = message_body(text, inside == Some(false));
        writeln!(markdown, "## [{role}]{marker}\n{body}\n")?;
        let mut message = serde_json::Value::from_iter([("role", role), ("text", body)]);
        if let Some(inside) = inside {
            message["rowid"] = id.into();
            message["in_chunk"] = inside.into();
        }
        messages.push(message);
    }
    Ok(messages.into())
}

fn show(
    conn: &Connection,
    prefix: &str,
    turn: Option<(i64, &str)>,
    window: i64,
    verbose: bool,
) -> Result<CommandOutput> {
    let conn = &conn.unchecked_transaction()?;
    let session = read::resolve_session(conn, prefix)?;
    let session_id = ansi::strip_control_chars(&session.session_id);
    let mut markdown = format!(
        "# {}\n- session_id: {session_id}\n- date: {}\n- project: {}\n- source: {}\n",
        ansi::strip_control_chars(&session.slug),
        format_timestamp(session.timestamp),
        ansi::strip_control_chars(&session.project),
        session.source
    );
    let mut data = serde_json::json!(session);
    let window = if let Some((id, expected)) = turn {
        let changed = || {
            RecallError::Usage("The indexed conversation changed. Run recall search again.".into())
        };
        let bounds = read::chunk_bounds(conn, &session.session_id, id)?.ok_or_else(changed)?;
        if turn_digest(conn, &session.session_id, &bounds)?.as_deref() != Some(expected) {
            return Err(changed().into());
        }
        let radius = window.clamp(0, 50);
        writeln!(markdown, "- chunk: {id}\n- window: {radius}")?;
        data["chunk"] = id.into();
        data["window"] = radius.into();
        Some(Window { bounds, radius })
    } else {
        None
    };
    if verbose {
        writeln!(
            markdown,
            "- file: {}",
            ansi::strip_control_chars(&session.file_path)
        )?;
    }
    markdown.push('\n');
    data["messages"] = render_messages(conn, &session.session_id, window.as_ref(), &mut markdown)?;
    Ok(CommandOutput::ok(markdown, data))
}

pub(crate) fn run_show(
    session_id: &str,
    verbose: bool,
    turn: Option<(i64, &str)>,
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
        show(&index.conn, session_id, turn, window, verbose)
    };
    let out = shown.map_err(|error| index.fail(error))?;
    Ok(out.with_degraded_note(index.stale_note))
}

#[cfg(test)]
mod tests;
