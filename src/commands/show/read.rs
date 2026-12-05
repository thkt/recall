use crate::{
    ansi,
    error::RecallError,
    parser::{SessionData, Source},
    search::filter::like_prefix,
};
use anyhow::Result;
use itertools::Itertools;
use rusqlite::{Connection, OptionalExtension};
use std::ops::RangeInclusive;
use tracing::warn;

pub(super) enum Content {
    Messages(Option<RangeInclusive<i64>>),
    Legacy(String),
}

pub(super) fn resolve_session(conn: &Connection, session_id: &str) -> Result<SessionData> {
    let mut stmt = conn.prepare(
        "SELECT session_id, source, file_path, project, slug, timestamp \
         FROM sessions WHERE session_id LIKE ?1 ESCAPE '\\' ORDER BY session_id",
    )?;
    let rows = stmt.query_map([like_prefix(session_id)], |row| {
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
    rows.process_results(|matches| match matches.at_most_one() {
        Ok(Some(session)) => Ok(session),
        Ok(None) => Err(RecallError::Usage(format!("No session found matching '{session_id}'")).into()),
        Err(multiple) => {
            let labels = multiple.format_with("\n", |s, write| write(&format_args!(
                "  {}  {}", ansi::strip_control_chars(&s.session_id), ansi::strip_control_chars(&s.slug)
            )));
            Err(RecallError::Usage(format!(
                "Multiple sessions match '{session_id}':\n{labels}\nNarrow the session ID prefix to match exactly one session"
            )).into())
        }
    })?
}

pub(super) fn content(conn: &Connection, session_id: &str, chunk: Option<i64>) -> Result<Content> {
    let Some(chunk_id) = chunk else {
        return Ok(Content::Messages(None));
    };
    let (chunk_session, content, lo, hi): (String, String, Option<i64>, Option<i64>) = conn
        .query_row(
            "SELECT session_id, content, src_rowid_lo, src_rowid_hi \
         FROM qa_chunks WHERE id = ?1",
            [chunk_id],
            |row| row.try_into(),
        )
        .optional()?
        .ok_or_else(|| RecallError::Usage(format!("No chunk found with id {chunk_id}")))?;

    if chunk_session != session_id {
        return Err(RecallError::Usage(format!(
            "chunk {chunk_id} belongs to session '{}', not '{}'",
            ansi::strip_control_chars(&chunk_session),
            ansi::strip_control_chars(session_id)
        ))
        .into());
    }

    Ok(match lo.zip(hi) {
        Some((lo, hi)) => Content::Messages(Some(lo..=hi)),
        None => Content::Legacy(content),
    })
}
