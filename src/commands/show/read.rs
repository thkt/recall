use crate::{
    ansi,
    error::RecallError,
    parser::{SessionData, Source},
    search::filter::like_prefix,
};
use anyhow::Result;
use itertools::Itertools;
use rusqlite::{Connection, OptionalExtension};
use tracing::warn;

pub(super) fn resolve_session(
    conn: &Connection,
    session_id: Option<&str>,
    chunk: Option<i64>,
) -> Result<SessionData> {
    let select = "SELECT session_id, source, file_path, project, slug, timestamp FROM sessions";
    let decode = |row: &rusqlite::Row<'_>| {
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
    };
    let Some(session_id) = session_id else {
        let id = chunk.ok_or_else(|| {
            RecallError::Usage("A session ID or verified chunk is required".into())
        })?;
        let sql =
            format!("{select} WHERE session_id = (SELECT session_id FROM qa_chunks WHERE id = ?1)");
        return conn
            .query_row(&sql, [id], decode)
            .optional()?
            .ok_or_else(|| {
                RecallError::Usage(format!(
                    "No session found for chunk {id}. Run recall search again."
                ))
                .into()
            });
    };
    let exact = format!("{select} WHERE session_id = ?1");
    if let Some(session) = conn.query_row(&exact, [session_id], decode).optional()? {
        return Ok(session);
    }
    let mut stmt = conn.prepare(&format!(
        "{select} WHERE session_id LIKE ?1 ESCAPE '\\' ORDER BY session_id"
    ))?;
    let rows = stmt.query_map([like_prefix(session_id)], decode)?;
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
