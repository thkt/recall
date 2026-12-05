use std::mem::transmute;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;

use crate::embedder::quantize_int8;
use crate::embedding::EMBEDDING_DIMS;
use crate::runtime::info;
use anyhow::Result;
use rusqlite::auto_extension::RawAutoExtension;
use rusqlite::ffi::{SQLITE_OK, sqlite3_auto_extension};
use rusqlite::{
    Connection, OpenFlags, OptionalExtension, Params, Row, TransactionBehavior, types::FromSql,
};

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

mod vector_range;
pub(crate) use vector_range::{RECORD_VECTOR_RANGE, is_contiguous_range};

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
        "vec_rowid_lo IS NULL"
    };
}
pub(crate) use chunk_pending;

const MESSAGES_VOCAB_SQL: &str =
    "CREATE VIRTUAL TABLE IF NOT EXISTS messages_vocab USING fts5vocab(messages, row);";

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
            files_scanned INTEGER,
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
            vec_rowid_lo INTEGER,
            vec_rowid_hi INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_qa_chunks_session ON qa_chunks(session_id);"
    ))?;

    create_generation_tracking(conn)?;

    conn.execute_batch(&vec_chunks_table_sql())?;

    conn.execute_batch(MESSAGES_VOCAB_SQL)?;

    migrate_rowid_ranges(conn)?;
    conn.execute_batch(concat!(
        "CREATE INDEX IF NOT EXISTS idx_qa_chunks_pending ON qa_chunks(id) WHERE ",
        chunk_pending!()
    ))?;
    migrate_vectors_to_int8_if_needed(conn)
}

const INT8_VECTOR_COLUMN: &str = "embedding INT8[";

fn vec_chunks_table_sql() -> String {
    format!(
        "CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
            {INT8_VECTOR_COLUMN}{EMBEDDING_DIMS}],
            +chunk_id INTEGER,
            +sub_idx INTEGER
        );"
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VectorStorage {
    Float32,
    Int8,
}

impl VectorStorage {
    pub(crate) fn bind_vector(self, values: &[f32]) -> (Vec<u8>, &'static str) {
        match self {
            Self::Float32 => (bytemuck::cast_slice(values).to_vec(), "?"),
            Self::Int8 => (quantize_int8(values.iter().copied()), "vec_int8(?)"),
        }
    }
}

pub(crate) fn vector_storage(conn: &Connection) -> Result<VectorStorage> {
    let definition = table_def(conn, "vec_chunks")?.unwrap_or_default();
    Ok(if definition.contains(INT8_VECTOR_COLUMN) {
        VectorStorage::Int8
    } else {
        VectorStorage::Float32
    })
}

type StoredVector = (i64, i64, Option<i64>, Vec<u8>);

fn read_float_vector(row: &Row<'_>) -> Result<StoredVector> {
    let (rowid, chunk, sub) = row.try_into()?;
    let value = row.get_ref(3)?;
    let bytes = value.as_blob().map_err(|_| {
        rusqlite::Error::InvalidColumnType(3, "embedding".into(), value.data_type())
    })?;
    anyhow::ensure!(
        bytes.len() == EMBEDDING_DIMS * size_of::<f32>(),
        "a stored embedding holds {} bytes, not {EMBEDDING_DIMS} float32 values",
        bytes.len()
    );
    let (components, _) = bytes.as_chunks::<4>();
    let quantized = quantize_int8(components.iter().copied().map(f32::from_le_bytes));
    Ok((rowid, chunk, sub, quantized))
}

fn migrate_vectors_to_int8_if_needed(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if vector_storage(&tx)? == VectorStorage::Int8 {
        tx.commit()?;
        return Ok(());
    }
    info("recall: storing embeddings as int8 to shrink the vector table; this runs once");
    let vectors = tx
        .prepare("SELECT rowid, chunk_id, sub_idx, embedding FROM vec_chunks")?
        .query_and_then([], read_float_vector)?
        .collect::<Result<Vec<_>>>()?;
    tx.execute_batch("DROP TABLE vec_chunks;")?;
    tx.execute_batch(&vec_chunks_table_sql())?;
    execute_rows(
        &mut tx.prepare(
            "INSERT INTO vec_chunks (rowid, chunk_id, sub_idx, embedding) \
         VALUES (?1, ?2, ?3, vec_int8(?4))",
        )?,
        vectors,
    )?;
    tx.commit()?;
    conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))?;
    Ok(())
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

pub(crate) fn table_def(conn: &Connection, name: &str) -> Result<Option<String>> {
    let mut query =
        conn.prepare_cached("SELECT sql FROM sqlite_master WHERE type='table' AND name=?1")?;
    Ok(query.query_row([name], |row| row.get(0)).optional()?)
}

pub(crate) const EMPTY_MESSAGE_RANGE: (i64, i64) = (1, 0);

fn migrate_rowid_ranges(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    for (table, prefix, owner) in [
        ("sessions", "message_rowid", "session's messages"),
        ("qa_chunks", "vec_rowid", "chunk's embeddings"),
    ] {
        let lo = format!("{prefix}_lo");
        if table_def(&tx, table)?.is_some_and(|sql| !sql.contains(&lo)) {
            info(&format!(
                "recall: recording where each {owner} are stored; this runs once"
            ));
            tx.execute_batch(&format!(
                "ALTER TABLE {table} ADD COLUMN {lo} INTEGER;
                 ALTER TABLE {table} ADD COLUMN {prefix}_hi INTEGER;"
            ))?;
            if table == "sessions" {
                tx.execute_batch(
                    "DELETE FROM messages WHERE NOT EXISTS
                    (SELECT 1 FROM sessions s WHERE s.session_id = messages.session_id);",
                )?;
                record_message_ranges(&tx)?;
            } else {
                record_vector_ranges(&tx)?;
            }
        }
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

pub(crate) const DELETE_CHUNK_VECTOR: &str =
    "DELETE FROM vec_chunks WHERE rowid = ?1 AND chunk_id = ?2";

pub(crate) fn delete_chunk_vectors(
    conn: &Connection,
    chunk_id: i64,
    lo: i64,
    hi: i64,
) -> Result<()> {
    let mut delete = conn.prepare_cached(DELETE_CHUNK_VECTOR)?;
    execute_rows(&mut delete, (lo..=hi).map(|rowid| (rowid, chunk_id)))
}

pub(crate) enum ChunkRemoval<'a> {
    Session(&'a str),
    Unmatched { ids: &'a str, has_vectors: bool },
}

impl ChunkRemoval<'_> {
    pub(crate) fn execute(self, tx: &rusqlite::Transaction) -> Result<usize> {
        let (predicate, key, has_vectors) = match self {
            Self::Session(session) => ("session_id = ?1", session, true),
            Self::Unmatched { ids, has_vectors } => {
                ("id IN (SELECT value FROM json_each(?1))", ids, has_vectors)
            }
        };
        if has_vectors {
            let mut ranges = tx.prepare_cached(&format!(
                "SELECT id, vec_rowid_lo, vec_rowid_hi FROM qa_chunks
                 WHERE {predicate} AND vec_rowid_lo IS NOT NULL ORDER BY id"
            ))?;
            let mut rows = ranges.query([key])?;
            while let Some(row) = rows.next()? {
                delete_chunk_vectors(tx, row.get(0)?, row.get(1)?, row.get(2)?)?;
            }
        }
        Ok(tx
            .prepare_cached(&format!("DELETE FROM qa_chunks WHERE {predicate}"))?
            .execute([key])?)
    }
}

fn record_vector_ranges(tx: &rusqlite::Transaction) -> Result<()> {
    let mut vectors: Vec<(i64, i64)> = read_tuples(tx, "SELECT rowid, chunk_id FROM vec_chunks")?;
    vectors.sort_unstable_by_key(|&(rowid, owner)| (owner, rowid));
    let mut chunk_exists = tx.prepare("SELECT 1 FROM qa_chunks WHERE id = ?1")?;
    let mut record = tx.prepare(RECORD_VECTOR_RANGE)?;
    let mut delete = tx.prepare(DELETE_CHUNK_VECTOR)?;
    for group in vectors.chunk_by(|a, b| a.1 == b.1) {
        let (lo, chunk_id) = group[0];
        let hi = group[group.len() - 1].0;
        if is_contiguous_range(lo, hi, group.len()) {
            record.execute(rusqlite::params![lo, hi, chunk_id])?;
        } else if chunk_exists.exists([chunk_id])? {
            execute_rows(&mut delete, group.iter().copied())?;
        }
    }
    Ok(())
}

pub(crate) fn compact_and_checkpoint(conn: &Connection) -> Result<i64> {
    conn.execute_batch("VACUUM")?;
    Ok(read_scalar(conn, "PRAGMA wal_checkpoint(TRUNCATE)", [])?)
}

pub(crate) fn open_existing_db(path: &Path) -> Result<Connection> {
    open_connection(path, OpenFlags::default() - OpenFlags::SQLITE_OPEN_CREATE)
}

pub(crate) const ORPHAN_EMBEDDINGS: &str =
    "FROM vec_chunks WHERE NOT EXISTS (SELECT 1 FROM qa_chunks WHERE id = chunk_id)";

pub(crate) fn fix_orphan_embeddings(conn: &Connection) -> Result<usize> {
    Ok(conn.execute(&format!("DELETE {ORPHAN_EMBEDDINGS}"), [])?)
}

#[cfg(test)]
pub(crate) use tests::{
    SESSIONS_V0_14, embeddings, open_v0_14_index, replace_with_float32_vectors, setup_test_db,
};
#[cfg(test)]
mod tests;
