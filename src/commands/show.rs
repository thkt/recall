use crate::parser::Source;
use crate::{ansi, commands::ReadIndex, envelope::CommandOutput, error::RecallError, turn};
use anyhow::Result;
use rusqlite::Connection;
use serde::Serialize;
use std::borrow::Cow;
use std::path::Path;

mod read;

pub(crate) const DEFAULT_WINDOW: i64 = 5;
const MAX_MSG_CHARS: usize = 4000;

#[derive(Debug, Serialize)]
pub(crate) struct Conversation {
    #[serde(skip_serializing_if = "Option::is_none")]
    chunk: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_path: Option<String>,
    messages: Vec<Message>,
    project: String,
    session_id: String,
    slug: String,
    source: Source,
    timestamp: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    window: Option<i64>,
}

#[derive(Debug, Serialize)]
struct Message {
    #[serde(skip_serializing_if = "Option::is_none")]
    in_chunk: Option<bool>,
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    rowid: Option<i64>,
    text: String,
}

fn clean(text: String) -> String {
    match ansi::strip_control_chars(&text) {
        Cow::Borrowed(_) => text,
        Cow::Owned(clean) => clean,
    }
}

fn conversation(conn: &Connection, session: &str) -> Result<Vec<Message>> {
    let mut stmt = conn.prepare(
        "SELECT id, c1 AS role, c2 AS text FROM messages_content WHERE c0 = ?1 ORDER BY id",
    )?;
    let messages = stmt
        .query_map([session], |row| {
            Ok(Message {
                in_chunk: None,
                role: clean(row.get(1)?),
                rowid: None,
                text: clean(row.get(2)?),
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(messages)
}

fn exchange(
    conn: &Connection,
    session: &str,
    chunk: i64,
    expected: &str,
    radius: i64,
) -> Result<Vec<Message>> {
    let mut messages = Vec::new();
    let bounds = turn::read_verified(conn, session, chunk, expected, |id, role, text| {
        messages.push(Message {
            in_chunk: Some(true),
            role: ansi::strip_control_chars(role).into_owned(),
            rowid: Some(id),
            text: ansi::strip_control_chars(text).into_owned(),
        });
    })?;
    if radius > 0 {
        let mut stmt = conn.prepare(
            "WITH owned AS NOT MATERIALIZED (
                SELECT id, c1 AS role, c2 AS text FROM messages_content WHERE c0 = ?1
             ), preceding AS (
                SELECT id FROM owned WHERE id < ?2 ORDER BY id DESC LIMIT ?4
             ), following AS (
                SELECT id FROM owned WHERE id > ?3 ORDER BY id LIMIT ?4
             )
             SELECT id, role, text FROM owned
             WHERE id IN (SELECT id FROM preceding UNION ALL SELECT id FROM following)
             ORDER BY id",
        )?;
        let mut rows = stmt.query((session, bounds.start(), bounds.end(), radius))?;
        let mut before = Vec::new();
        while let Some(record) = rows.next()? {
            let (id, role, text): (i64, String, String) = record.try_into()?;
            let mut text = clean(text);
            if let Some((end, _)) = text.char_indices().nth(MAX_MSG_CHARS) {
                text.truncate(end);
                text.push('…');
            }
            text.shrink_to_fit();
            let message = Message {
                in_chunk: Some(false),
                role: clean(role),
                rowid: Some(id),
                text,
            };
            if id < *bounds.start() {
                before.push(message);
            } else {
                messages.push(message);
            }
        }
        messages.splice(..0, before);
    }
    Ok(messages)
}

fn show(
    conn: &Connection,
    prefix: Option<&str>,
    turn: Option<(i64, &str)>,
    window: i64,
    verbose: bool,
) -> Result<CommandOutput> {
    let conn = &conn.unchecked_transaction()?;
    let session = read::resolve_session(conn, prefix, turn.map(|(id, _)| id))?;
    let radius = window.clamp(0, 50);
    let messages = match turn {
        Some((id, expected)) => exchange(conn, &session.session_id, id, expected, radius)?,
        None => conversation(conn, &session.session_id)?,
    };
    Ok(CommandOutput::conversation(Conversation {
        chunk: turn.map(|(id, _)| id),
        file_path: verbose.then(|| clean(session.file_path)),
        messages,
        project: clean(session.project),
        session_id: clean(session.session_id),
        slug: clean(session.slug),
        source: session.source,
        timestamp: session.timestamp,
        window: turn.map(|_| radius),
    }))
}

pub(crate) fn run_show(
    session_id: Option<&str>,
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
