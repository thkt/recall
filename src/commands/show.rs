use crate::{
    ansi,
    commands::{ReadIndex, resolve_db_path},
    date::format_timestamp,
    envelope::CommandOutput,
    error::RecallError,
    parser::SessionData,
};
use anyhow::Result;
use read::Content;
use std::fmt::Write;
use std::path::PathBuf;

mod read;

pub(crate) const DEFAULT_WINDOW: i64 = 5;
const MAX_MSG_CHARS: usize = 4000;

fn excerpt(text: &str) -> String {
    let mut text = ansi::strip_control_chars(text).into_owned();
    if let Some((end, _)) = text.char_indices().nth(MAX_MSG_CHARS) {
        text.truncate(end);
        text.push('…');
    }
    text
}

fn render(session: &SessionData, content: Content, verbose: bool) -> Result<CommandOutput> {
    let session_id = ansi::strip_control_chars(&session.session_id);
    let mut markdown = format!(
        "# {}\n- session_id: {session_id}\n- date: {}\n- project: {}\n- source: {}\n",
        ansi::strip_control_chars(&session.slug),
        format_timestamp(session.timestamp),
        ansi::strip_control_chars(&session.project),
        session.source
    );
    let mut data = serde_json::json!({
        "session_id": session.session_id,
        "slug": session.slug,
        "project": session.project,
        "source": session.source.to_string(),
        "timestamp": session.timestamp,
    });
    let (chunk, radius) = match &content {
        Content::Legacy { chunk, .. } => (Some(*chunk), None),
        Content::Messages { window, .. } => (
            window.as_ref().map(|w| w.chunk),
            window.as_ref().map(|w| w.radius),
        ),
    };
    if let Some(id) = chunk {
        writeln!(markdown, "- chunk: {id}")?;
        data["chunk"] = id.into();
    }
    if let Some(radius) = radius {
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
        Content::Legacy { content, .. } => {
            let hint = format!(
                "This chunk predates message-range tracking; run `recall show {session_id}` for the full conversation."
            );
            let body = excerpt(&content);
            writeln!(markdown, "{body}\n\n{hint}")?;
            data["content"] = body.into();
            data["next_step"] = hint.into();
            data["windowed"] = false.into();
        }
        Content::Messages { window, rows } => {
            let mut messages = Vec::with_capacity(rows.len());
            for (row, role, text) in rows {
                let mut message = serde_json::json!({"role":role});
                let (body, marker) = if let Some(w) = &window {
                    let inside = w.bounds.contains(&row);
                    message["rowid"] = row.into();
                    message["in_chunk"] = inside.into();
                    (excerpt(&text), if inside { " (chunk)" } else { "" })
                } else {
                    (ansi::strip_control_chars(&text).into_owned(), "")
                };
                writeln!(markdown, "## [{role}]{marker}\n{body}\n")?;
                message["text"] = body.into();
                messages.push(message);
            }
            data["messages"] = messages.into();
        }
    }
    Ok(CommandOutput::ok(markdown, data))
}

pub(crate) fn run_show(
    session_id: &str,
    verbose: bool,
    chunk: Option<i64>,
    window: i64,
    db_path: &Option<PathBuf>,
) -> Result<CommandOutput> {
    const MISSING: &str = "Database not found. Run `recall index` first.";
    let path = resolve_db_path(db_path)?;
    if !path.exists() {
        return Err(RecallError::Usage(MISSING.to_owned()).into());
    }

    let index = ReadIndex::open(&path)?;
    let shown = if index.is_never_indexed()? {
        Err(RecallError::Usage(MISSING.to_owned()).into())
    } else {
        read::load(&index.conn, session_id, chunk, window)
            .and_then(|(session, content)| render(&session, content, verbose))
    };
    match shown {
        Ok(out) => Ok(index.snapshot.finish(out)),
        Err(e) => Err(index.snapshot.fail(e)),
    }
}

#[cfg(test)]
mod tests;
