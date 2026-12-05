use super::digest::sha256_hex;
use anyhow::{Context, Result};
use rusqlite::Connection;
use serde::Serialize;
use serde_json::ser::Formatter;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{self, Write};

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

#[derive(Serialize)]
struct Message(#[serde(skip)] i64, String, String);

#[derive(Default, Serialize)]
struct Corpus {
    chunks: Vec<(String, String, Option<String>, usize, usize)>,
    messages: BTreeMap<String, Vec<Message>>,
}

pub fn snapshot(conn: &Connection) -> Result<Value> {
    let mut corpus = Corpus::default();
    let mut messages = conn
        .prepare("SELECT rowid, session_id, role, text FROM messages ORDER BY session_id, rowid")?;
    for row in messages.query_map([], |row| row.try_into())? {
        let (rowid, id, role, text) = row?;
        let session = corpus.messages.entry(id).or_default();
        session.push(Message(rowid, role, text));
    }
    let mut chunks = conn.prepare(
        "SELECT session_id, content, timestamp, src_rowid_lo, src_rowid_hi FROM qa_chunks",
    )?;
    let mut rows = chunks.query([])?;
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        let (content, timestamp) = (row.get(1)?, row.get(2)?);
        let position = |col| -> Result<usize> {
            let rowid = row.get(col)?;
            corpus
                .messages
                .get(&id)
                .and_then(|body| body.binary_search_by_key(&rowid, |msg| msg.0).ok())
                .context("chunk endpoint missing from session")
        };
        let (lo, hi) = (position(3)?, position(4)?);
        corpus.chunks.push((id, content, timestamp, lo, hi));
    }
    corpus.chunks.sort_unstable();
    let mut wire = serde_json::Serializer::with_formatter(Vec::new(), HistoricalJson);
    corpus.serialize(&mut wire)?;
    let pragma = |sql| conn.query_row(sql, [], |r| r.get::<_, i64>(0));
    let pages = pragma("PRAGMA page_count")?;
    let size = pragma("PRAGMA page_size")?;
    Ok(
        json!({"body_sha256":sha256_hex(wire.into_inner()),"sessions":corpus.messages.len(),
        "messages":corpus.messages.values().map(Vec::len).sum::<usize>(),"chunks":corpus.chunks.len(),"database_allocated_bytes":pages*size,
        "database_used_page_bytes":(pages-pragma("PRAGMA freelist_count")?)*size,
        "vector_values":"not inspected by this measurement; regression tests check exact retained blobs"}),
    )
}
