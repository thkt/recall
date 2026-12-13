use itertools::Itertools;
use sha2::{Digest, Sha256};
use std::mem::transmute;
use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;

use crate::embedding::EMBEDDING_DIMS;
use crate::runtime::info;
use anyhow::Result;
use rusqlite::auto_extension::RawAutoExtension;
use rusqlite::ffi::{SQLITE_OK, sqlite3_auto_extension};
use rusqlite::{
    Connection, OpenFlags, OptionalExtension, Params, Row, TransactionBehavior, types::FromSql,
};

pub(crate) fn turn_digest(
    conn: &Connection,
    session: &str,
    bounds: &RangeInclusive<i64>,
) -> Result<Option<String>> {
    let mut stmt = conn.prepare_cached(
        "SELECT role, text FROM messages WHERE session_id = ?1 AND rowid BETWEEN ?2 AND ?3 ORDER BY rowid"
    )?;
    let mut rows = stmt.query((session, bounds.start(), bounds.end()))?;
    let mut hash = Sha256::new();
    hash.update((session.len() as u64).to_be_bytes());
    hash.update(session);
    let mut found = false;
    while let Some(row) = rows.next()? {
        found = true;
        for i in [0, 1] {
            let Ok(value) = row.get_ref(i)?.as_str() else {
                return Ok(None);
            };
            hash.update((value.len() as u64).to_be_bytes());
            hash.update(value);
        }
    }
    Ok(found.then(|| format!("{:02x}", hash.finalize().iter().format(""))))
}

pub(crate) fn execute_rows<P: Params>(
    stmt: &mut rusqlite::Statement<'_>,
    rows: impl IntoIterator<Item = P>,
) -> Result<()> {
    for params in rows {
        stmt.execute(params)?;
    }
    Ok(())
}

pub(crate) fn json_ids(ids: impl Iterator<Item = impl serde::Serialize>) -> String {
    use serde::Serializer as _;
    let mut bytes = Vec::new();
    serde_json::Serializer::new(&mut bytes)
        .collect_seq(ids)
        .expect("database identifiers serialize");
    String::from_utf8(bytes).expect("JSON is UTF-8")
}

pub(crate) fn read_scalar<T: FromSql>(
    conn: &Connection,
    sql: &str,
    params: impl Params,
) -> rusqlite::Result<T> {
    conn.query_row(sql, params, |row| row.get(0))
}

pub(crate) fn read_rows<T, C: FromIterator<T>>(
    conn: &Connection,
    sql: &str,
    params: impl Params,
    decode: impl FnMut(&Row) -> rusqlite::Result<T>,
) -> rusqlite::Result<C> {
    conn.prepare(sql)?.query_map(params, decode)?.collect()
}

#[cfg(test)]
pub(crate) fn read_tuples<T>(conn: &Connection, sql: &str) -> rusqlite::Result<Vec<T>>
where
    for<'a> T: TryFrom<&'a Row<'a>, Error = rusqlite::Error>,
{
    read_rows(conn, sql, [], |row| row.try_into())
}

pub(crate) fn collect_present<T, C: FromIterator<T>>(
    rows: impl Iterator<Item = rusqlite::Result<Option<T>>>,
) -> Result<C> {
    Ok(rows
        .filter_map(Result::transpose)
        .collect::<rusqlite::Result<_>>()?)
}

const FTS_TOKENIZER: &str = "trigram";

mod readonly;
pub(crate) use readonly::open_db_readonly;

mod schema;
#[cfg(test)]
pub(crate) use schema::Refusal;
pub(crate) use schema::{SchemaState, require_supported_schema, schema_state};

#[allow(unsafe_code)]
fn ensure_sqlite_vec() -> anyhow::Result<()> {
    static REGISTER: OnceLock<i32> = OnceLock::new();
    let code = *REGISTER.get_or_init(|| unsafe {
        sqlite3_auto_extension(Some(transmute::<*const (), RawAutoExtension>(
            sqlite_vec::sqlite3_vec_init as *const (),
        )))
    });
    anyhow::ensure!(code == SQLITE_OK, "sqlite-vec registration failed: {code}");
    Ok(())
}

fn open_connection(path: &Path, flags: OpenFlags) -> Result<Connection> {
    ensure_sqlite_vec()?;
    let conn = Connection::open_with_flags(path, flags)?;
    conn.busy_timeout(Duration::from_secs(30))?;
    Ok(conn)
}

pub fn open_db(path: &Path) -> Result<Connection> {
    let mut conn = open_connection(path, OpenFlags::default())?;
    require_supported_schema(&conn)?;
    let _: String = read_scalar(&conn, "PRAGMA journal_mode=WAL", [])?;
    conn.execute_batch("PRAGMA synchronous=NORMAL;")?;
    create_schema(&mut conn)?;
    Ok(conn)
}

macro_rules! chunk_pending {
    () => {
        "embedded = 0"
    };
}
pub(crate) use chunk_pending;

macro_rules! embedded_chunks {
    () => {
        "SELECT id FROM qa_chunks WHERE embedded = 1"
    };
}
pub(crate) use embedded_chunks;

fn create_schema(conn: &mut Connection) -> Result<()> {
    conn.execute_batch(&format!(
        "CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            source TEXT,
            file_path TEXT,
            project TEXT,
            slug TEXT,
            timestamp INTEGER,
            mtime REAL,
            file_size INTEGER,
            session_type TEXT,
            chunks_indexed INTEGER,
            message_rowid_lo INTEGER,
            message_rowid_hi INTEGER
        );
        CREATE TABLE IF NOT EXISTS parse_diagnostics (
            file_path TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            invalid_json_lines INTEGER NOT NULL DEFAULT 0,
            invalid_utf8_lines INTEGER NOT NULL DEFAULT 0,
            incomplete_tail_lines INTEGER NOT NULL DEFAULT 0,
            read_error INTEGER NOT NULL DEFAULT 0
        );
        DROP INDEX IF EXISTS idx_sessions_project;
        DROP TRIGGER IF EXISTS qa_chunks_update_generation;
        CREATE INDEX IF NOT EXISTS idx_sessions_timestamp ON sessions(timestamp);
        CREATE TABLE IF NOT EXISTS session_files (
            session_id TEXT NOT NULL,
            path TEXT NOT NULL,
            PRIMARY KEY (session_id, path)
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS messages USING fts5(
            session_id UNINDEXED,
            role,
            text,
            tokenize='{FTS_TOKENIZER}'
        );
        CREATE TABLE IF NOT EXISTS qa_chunks (
            id INTEGER PRIMARY KEY,
            session_id TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp INTEGER,
            src_rowid_lo INTEGER,
            src_rowid_hi INTEGER,
            generation INTEGER NOT NULL DEFAULT 0,
            embedded INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_qa_chunks_session ON qa_chunks(session_id);"
    ))?;

    create_generation_tracking(conn)?;

    conn.execute_batch(&vec_chunks_table_sql())?;

    migrate_message_ranges(conn)?;
    conn.execute_batch(concat!(
        "CREATE INDEX IF NOT EXISTS idx_qa_chunks_pending ON qa_chunks(id) WHERE ",
        chunk_pending!()
    ))?;
    Ok(())
}

fn vec_chunks_table_sql() -> String {
    format!(
        "CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding INT8[{EMBEDDING_DIMS}]);"
    )
}

fn create_generation_tracking(conn: &mut Connection) -> Result<()> {
    if table_def(conn, "qa_chunk_generation")?.is_some() {
        return Ok(());
    }
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS qa_chunk_generation (
            singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
            value INTEGER NOT NULL CHECK (typeof(value) = 'integer' AND value >= 0)
         );
         INSERT OR IGNORE INTO qa_chunk_generation VALUES (1, 0);
         CREATE TRIGGER IF NOT EXISTS qa_chunks_insert_generation
         AFTER INSERT ON qa_chunks BEGIN
            UPDATE qa_chunk_generation SET value = value + 1 WHERE singleton = 1;
            UPDATE qa_chunks SET generation = (SELECT value FROM qa_chunk_generation)
            WHERE id = NEW.id;
         END;",
    )?;
    tx.commit()?;
    Ok(())
}

pub(crate) fn table_def(conn: &Connection, name: &str) -> rusqlite::Result<Option<String>> {
    let mut query =
        conn.prepare_cached("SELECT sql FROM sqlite_master WHERE type='table' AND name=?1")?;
    query.query_row([name], |row| row.get(0)).optional()
}

pub(crate) const EMPTY_MESSAGE_RANGE: (i64, i64) = (1, 0);

fn migrate_message_ranges(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if table_def(&tx, "sessions")?.is_some_and(|sql| !sql.contains("message_rowid_lo")) {
        info("recall: recording where each session's messages are stored; this runs once");
        tx.execute_batch(
            "ALTER TABLE sessions ADD COLUMN message_rowid_lo INTEGER;
             ALTER TABLE sessions ADD COLUMN message_rowid_hi INTEGER;
             DELETE FROM messages WHERE NOT EXISTS
                (SELECT 1 FROM sessions s WHERE s.session_id = messages.session_id);",
        )?;
        record_message_ranges(&tx)?;
    }
    tx.commit()?;
    Ok(())
}

pub(crate) fn record_message_ranges(conn: &Connection) -> Result<()> {
    let (empty_lo, empty_hi) = EMPTY_MESSAGE_RANGE;
    conn.execute_batch(&format!(
        "UPDATE sessions SET message_rowid_lo = r.lo, message_rowid_hi = r.hi
         FROM (SELECT session_id, min(rowid) AS lo, max(rowid) AS hi
               FROM messages GROUP BY session_id) AS r WHERE r.session_id = sessions.session_id;
         UPDATE sessions SET message_rowid_lo = {empty_lo}, message_rowid_hi = {empty_hi}
         WHERE message_rowid_lo IS NULL;"
    ))?;
    Ok(())
}

pub(crate) const DELETE_CHUNK_VECTOR: &str = "DELETE FROM vec_chunks WHERE rowid = ?1";

pub(crate) enum ChunkRemoval<'a> {
    Session(&'a str),
    Unmatched(&'a str),
}

impl ChunkRemoval<'_> {
    pub(crate) fn execute(self, tx: &rusqlite::Transaction) -> Result<usize> {
        let (sql, key) = match self {
            Self::Session(session) => (
                "DELETE FROM qa_chunks WHERE session_id = ?1 RETURNING id",
                session,
            ),
            Self::Unmatched(ids) => (
                "DELETE FROM qa_chunks WHERE id IN (SELECT value FROM json_each(?1)) RETURNING id",
                ids,
            ),
        };
        let mut chunks = tx.prepare_cached(sql)?;
        let mut vectors = tx.prepare_cached(DELETE_CHUNK_VECTOR)?;
        let mut removed = 0;
        let mut rows = chunks.query([key])?;
        while let Some(row) = rows.next()? {
            vectors.execute([row.get::<_, i64>(0)?])?;
            removed += 1;
        }
        Ok(removed)
    }
}

pub(crate) fn compact_and_checkpoint(conn: &Connection) -> Result<i64> {
    conn.execute_batch("VACUUM")?;
    Ok(read_scalar(conn, "PRAGMA wal_checkpoint(TRUNCATE)", [])?)
}

pub(crate) fn open_existing_db(path: &Path) -> Result<Connection> {
    open_connection(path, OpenFlags::default() - OpenFlags::SQLITE_OPEN_CREATE)
}

pub(crate) const ORPHAN_EMBEDDINGS: &str = concat!(
    "FROM vec_chunks WHERE NOT EXISTS (",
    embedded_chunks!(),
    " AND id = vec_chunks.rowid)"
);

pub(crate) fn fix_orphan_embeddings(conn: &Connection) -> Result<usize> {
    Ok(conn.execute(&format!("DELETE {ORPHAN_EMBEDDINGS}"), [])?)
}

#[cfg(test)]
pub(crate) use tests::{
    SESSIONS_V0_14, VECTOR_RANGE_CONTENT, VECTOR_RANGE_FORMS, embeddings,
    seed_index_with_vector_ranges, setup_test_db,
};
#[cfg(test)]
mod tests;
