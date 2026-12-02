use anyhow::{Context, Result};
use rusqlite::{Connection, OpenFlags};
use serde::Serialize;
use serde_json::ser::Formatter;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{self, Write};

// Match json.dumps separators for the ASCII corpus, so previous digests remain comparable.
struct HistoricalJson;
impl Formatter for HistoricalJson {
    fn begin_array_value<W: Write + ?Sized>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }
    fn begin_object_key<W: Write + ?Sized>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(w, first)
    }
    fn begin_object_value<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

pub fn open(db: &Path) -> Result<Connection> {
    Ok(Connection::open_with_flags(
        db,
        OpenFlags::SQLITE_OPEN_READ_ONLY,
    )?)
}

pub fn snapshot(conn: &Connection) -> Result<Value> {
    let mut sessions = BTreeMap::<String, Vec<(String, String)>>::new();
    let mut positions = HashMap::new();
    let mut messages = conn
        .prepare("SELECT rowid, session_id, role, text FROM messages ORDER BY session_id, rowid")?;
    let mut rows = messages.query([])?;
    while let Some(row) = rows.next()? {
        let id: String = row.get(1)?;
        let body = sessions.entry(id.clone()).or_default();
        positions.insert((id, row.get::<_, i64>(0)?), body.len());
        body.push((row.get(2)?, row.get(3)?));
    }
    let mut stmt = conn.prepare(
        "SELECT session_id, content, timestamp, src_rowid_lo, src_rowid_hi FROM qa_chunks",
    )?;
    let mut rows = stmt.query([])?;
    let mut chunks = Vec::new();
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        let position = |column: usize| -> Result<usize> {
            Ok(*positions
                .get(&(id.clone(), row.get(column)?))
                .context("chunk endpoint missing from session")?)
        };
        chunks.push((
            id.clone(),
            row.get::<_, String>(1)?,
            row.get::<_, Option<String>>(2)?,
            position(3)?,
            position(4)?,
        ));
    }
    chunks.sort_unstable();
    let mut bytes = Vec::new();
    json!({"chunks":chunks,"messages":sessions}).serialize(
        &mut serde_json::Serializer::with_formatter(&mut bytes, HistoricalJson),
    )?;
    let hash = Sha256::digest(bytes);
    let pragma = |sql| conn.query_row(sql, [], |r| r.get::<_, i64>(0));
    let pages = pragma("PRAGMA page_count")?;
    let size = pragma("PRAGMA page_size")?;
    Ok(
        json!({"body_sha256":super::hex(&hash),"sessions":sessions.len(),
        "messages":positions.len(),"chunks":chunks.len(),"database_allocated_bytes":pages*size,
        "database_used_page_bytes":(pages-pragma("PRAGMA freelist_count")?)*size,
        "vector_values":"not inspected by this measurement; regression tests check exact retained blobs"}),
    )
}
