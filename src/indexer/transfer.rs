use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{ReuseStats, store_session};
use crate::commands::{ReadIndex, open_or_create_db};
use crate::envelope::CommandOutput;
use crate::error::RecallError;
use crate::parser::parent_session_id;
use crate::parser::{Message, ParseResult, Role, SessionData, SessionOrigin, Source};

#[derive(Serialize, Deserialize)]
struct Record {
    version: u32,
    #[serde(flatten)]
    metadata: SessionData,
    automated: bool,
    parent_session_id: Option<String>,
    messages: Vec<Message>,
    scanned_files: Vec<String>,
}

fn messages(conn: &Connection, id: &str) -> Result<Vec<Message>> {
    let mut stmt =
        conn.prepare_cached("SELECT c1,c2 FROM messages_content WHERE c0=? ORDER BY id")?;
    let mut rows = stmt.query([id])?;
    let mut result = Vec::new();
    while let Some(row) = rows.next()? {
        result.push(Message {
            role: Role::from_db(row.get_ref(0)?.as_str()?).context("invalid message role")?,
            text: row.get(1)?,
        });
    }
    Ok(result)
}

pub(crate) fn export(path: &Path) -> Result<CommandOutput> {
    let missing = || RecallError::Usage("Database not found. Run `recall index` first.".to_owned());
    ensure!(path.try_exists()?, missing());
    let index = ReadIndex::open(path)?;
    ensure!(!index.is_never_indexed()?, missing());
    if let Some(note) = index.stale_note {
        return Err(RecallError::TempFailure(note).into());
    }
    let conn = index.conn;
    let mut stmt = conn.prepare("SELECT session_id,source,project,slug,timestamp,session_type,file_path FROM sessions WHERE file_path NOT GLOB 'import:*' ORDER BY session_id")?;
    let mut files =
        conn.prepare("SELECT path FROM session_files WHERE session_id=? ORDER BY path")?;
    let mut rows = stmt.query([])?;
    let mut out = BufWriter::new(io::stdout().lock());
    while let Some(row) = rows.next()? {
        let session_id: String = row.get(0)?;
        let record = Record {
            version: 1,
            parent_session_id: parent_session_id(row.get_ref(6)?.as_str()?).map(String::from),
            messages: messages(&conn, &session_id)?,
            scanned_files: files
                .query_map([&session_id], |r| r.get(0))?
                .collect::<Result<_, _>>()?,
            automated: row.get::<_, Option<String>>(5)?.as_deref() == Some("automated"),
            metadata: SessionData {
                session_id,
                file_path: String::new(),
                source: Source::from_db(row.get_ref(1)?.as_str()?).context("invalid source")?,
                project: row.get(2)?,
                slug: row.get(3)?,
                timestamp: row.get(4)?,
            },
        };
        serde_json::to_writer(&mut out, &record).map_err(io::Error::from)?;
        writeln!(out)?;
    }
    out.flush()?;
    Ok(CommandOutput::ok(json!(null)))
}

pub(super) fn protect_import(conn: &Connection, parsed: &mut ParseResult) -> Result<bool> {
    let id = &parsed.metadata.session_id;
    let Some((source, path)): Option<(String, String)> = conn
        .prepare_cached("SELECT source, file_path FROM sessions WHERE session_id=? AND file_path GLOB 'import:*'")?
        .query_row([id], |r| r.try_into())
        .optional()?
    else {
        return Ok(false);
    };
    let prior = messages(conn, id)?;
    if source == parsed.metadata.source.as_str() {
        if prior.starts_with(&parsed.messages) {
            return Ok(true);
        }
        if parsed.messages.starts_with(&prior) {
            parsed.metadata.file_path = path;
            return Ok(false);
        }
    }
    tracing::warn!(?id, "keeping imported history because local log differs");
    Ok(true)
}

pub(crate) fn import(path: &Path, file: &Path) -> Result<CommandOutput> {
    let input = BufReader::new(File::open(file)?);
    let mut conn = open_or_create_db(path)?;
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let (mut imported, mut skipped, mut conflicts) = (0_u64, 0_u64, 0_u64);
    for (i, line) in input.split(b'\n').enumerate() {
        let invalid =
            || RecallError::DataError(format!("invalid archive record at line {}", i + 1));
        let mut record: Record = serde_json::from_slice(&line?).map_err(|_| invalid())?;
        let id = &record.metadata.session_id;
        ensure!(
            record.version == 1 && !id.is_empty() && !id.contains(char::is_control),
            invalid()
        );
        record.metadata.file_path = match record.parent_session_id {
            Some(parent) => {
                ensure!(
                    !parent.is_empty()
                        && !parent.contains('/')
                        && !parent.contains(char::is_control),
                    invalid()
                );
                format!("import:/{parent}/subagents/{id}")
            }
            None => format!("import:{id}"),
        };
        let existing: Option<String> = tx
            .prepare_cached("SELECT source FROM sessions WHERE session_id=?")?
            .query_row([id], |r| r.get(0))
            .optional()?;
        if let Some(source) = existing {
            let prior = messages(&tx, id)?;
            let same = source == record.metadata.source.as_str();
            if same && prior.starts_with(&record.messages) {
                skipped += 1;
                continue;
            }
            if !same || !record.messages.starts_with(&prior) {
                tracing::warn!(?id, "conflicting history; keeping existing conversation");
                conflicts += 1;
                continue;
            }
        }
        record.scanned_files.sort_unstable();
        record.scanned_files.dedup();
        let parsed = ParseResult {
            metadata: record.metadata,
            messages: record.messages,
            scanned_files: record.scanned_files,
            diagnostics: Default::default(),
            origin: SessionOrigin {
                automation_observed: record.automated,
                ..Default::default()
            },
        };
        store_session(&tx, None, parsed, true, &mut ReuseStats::default())?;
        imported += 1;
    }
    tx.commit()?;
    Ok(CommandOutput::with_warnings(
        json!({"imported":imported,"skipped":skipped,"conflicts":conflicts}),
        (conflicts > 0)
            .then(|| format!("kept {conflicts} conflicting conversations unchanged"))
            .into_iter()
            .collect(),
    ))
}
