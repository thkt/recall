use crate::{
    ansi,
    error::RecallError,
    parser::{SessionData, Source},
    search::filter::like_prefix,
};
use anyhow::Result;
use rusqlite::{Connection, OptionalExtension};
use std::ops::RangeInclusive;
use tracing::warn;

const MAX_WINDOW: i64 = 50;

pub(super) struct Window {
    pub(super) chunk: i64,
    pub(super) radius: usize,
    pub(super) bounds: RangeInclusive<i64>,
}

pub(super) enum Content {
    Messages {
        window: Option<Window>,
        rows: Vec<(i64, String, String)>,
    },
    Legacy {
        chunk: i64,
        content: String,
    },
}

fn resolve_session(conn: &Connection, session_id: &str) -> Result<SessionData> {
    let mut stmt = conn.prepare(
        "SELECT session_id, source, file_path, project, slug, timestamp \
         FROM sessions WHERE session_id LIKE ?1 ESCAPE '\\' ORDER BY session_id",
    )?;
    let pattern = like_prefix(session_id);
    let rows = stmt.query_map([&pattern], |row| {
        let source_str: String = row.get(1)?;
        Ok(SessionData {
            session_id: row.get(0)?,
            source: Source::from_db(&source_str).unwrap_or_else(|| {
                warn!(source = %source_str, "unknown source, defaulting to claude");
                Source::Claude
            }),
            file_path: row.get(2)?,
            project: row.get(3)?,
            slug: row.get(4)?,
            timestamp: row.get(5)?,
        })
    })?;
    let matches: Vec<SessionData> = rows.collect::<rusqlite::Result<Vec<_>>>()?;

    if matches.is_empty() {
        return Err(RecallError::Usage(format!("No session found matching '{session_id}'")).into());
    }
    if matches.len() > 1 {
        let mut msg = format!("Multiple sessions match '{session_id}':\n");
        for s in &matches {
            msg.push_str(&format!(
                "  {}  {}\n",
                ansi::strip_control_chars(&s.session_id),
                ansi::strip_control_chars(&s.slug)
            ));
        }
        msg.push_str("Narrow the session ID prefix to match exactly one session");
        return Err(RecallError::Usage(msg).into());
    }
    Ok(matches.into_iter().next().expect("exactly one match"))
}

pub(super) fn load(
    conn: &Connection,
    prefix: &str,
    chunk: Option<i64>,
    radius: i64,
) -> Result<(SessionData, Content)> {
    let session = resolve_session(conn, prefix)?;
    let window = if let Some(chunk_id) = chunk {
        let (chunk_session, content, lo, hi) = conn
            .query_row(
                "SELECT session_id, content, src_rowid_lo, src_rowid_hi \
             FROM qa_chunks WHERE id = ?1",
                [chunk_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, Option<i64>>(2)?,
                        row.get::<_, Option<i64>>(3)?,
                    ))
                },
            )
            .optional()?
            .ok_or_else(|| RecallError::Usage(format!("No chunk found with id {chunk_id}")))?;

        if chunk_session != session.session_id {
            return Err(RecallError::Usage(format!(
                "chunk {chunk_id} belongs to session '{}', not '{}'",
                ansi::strip_control_chars(&chunk_session),
                ansi::strip_control_chars(&session.session_id)
            ))
            .into());
        }

        let Some((lo, hi)) = lo.zip(hi) else {
            return Ok((
                session,
                Content::Legacy {
                    chunk: chunk_id,
                    content,
                },
            ));
        };
        Some(Window {
            chunk: chunk_id,
            radius: radius.clamp(0, MAX_WINDOW) as usize,
            bounds: lo..=hi,
        })
    } else {
        None
    };
    // SQLite includes column positions in errors for unreadable saved messages.
    let columns = if window.is_some() {
        "rowid, role, text"
    } else {
        "role, text, rowid"
    };
    let mut stmt = conn.prepare(&format!(
        "SELECT {columns} FROM messages WHERE session_id = ?1 ORDER BY rowid"
    ))?;
    let rowid = stmt.column_index("rowid")?;
    let role = stmt.column_index("role")?;
    let text = stmt.column_index("text")?;
    let rows = stmt.query_map([&session.session_id], |row| {
        Ok((row.get(rowid)?, row.get(role)?, row.get(text)?))
    })?;
    let mut rows: Vec<(i64, String, String)> = rows.collect::<rusqlite::Result<Vec<_>>>()?;

    if let Some(w) = &window {
        let first = rows.partition_point(|(id, ..)| id < w.bounds.start());
        let end = rows.partition_point(|(id, ..)| id <= w.bounds.end());
        if first < end {
            rows.truncate(end.saturating_add(w.radius));
            rows.drain(..first.saturating_sub(w.radius));
        } else {
            rows.clear();
        }
    }
    Ok((session, Content::Messages { window, rows }))
}
