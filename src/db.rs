use std::collections::BTreeMap;
use std::ffi::c_char;
use std::mem::transmute;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;

use crate::embedder::quantize_int8;
use crate::embedding::EMBEDDING_DIMS;
use crate::runtime::info;
use anyhow::Result;
use rusqlite::ffi::{SQLITE_OK, sqlite3, sqlite3_api_routines, sqlite3_auto_extension};
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior};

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
    // SAFETY: sqlite-vec's FFI declaration erases the arguments of sqlite3_vec_init.
    // Its pinned SQLite extension ABI matches the callback signature used below.
    let code = *REGISTER.get_or_init(|| unsafe {
        sqlite3_auto_extension(Some(transmute::<
            *const (),
            unsafe extern "C" fn(
                *mut sqlite3,
                *mut *mut c_char,
                *const sqlite3_api_routines,
            ) -> i32,
        >(sqlite_vec::sqlite3_vec_init as *const ())))
    });
    anyhow::ensure!(code == SQLITE_OK, "sqlite-vec registration failed: {code}");
    Ok(())
}

pub fn open_db(path: &Path) -> Result<Connection> {
    ensure_sqlite_vec()?;
    let mut conn = Connection::open(path)?;
    conn.busy_timeout(Duration::from_secs(30))?;
    require_supported_schema(&conn)?;
    let _: String = conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0))?;
    conn.execute_batch("PRAGMA synchronous=NORMAL;")?;
    create_schema(&mut conn)?;
    Ok(conn)
}

const MESSAGES_VOCAB_SQL: &str =
    "CREATE VIRTUAL TABLE IF NOT EXISTS messages_vocab USING fts5vocab(messages, row);";

fn messages_table_sql() -> String {
    format!(
        "CREATE VIRTUAL TABLE IF NOT EXISTS messages USING fts5(
            session_id UNINDEXED,
            role,
            text,
            tokenize='{FTS_TOKENIZER}'
        );"
    )
}

fn create_schema(conn: &mut Connection) -> Result<()> {
    conn.execute_batch(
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
        );",
    )?;

    conn.execute_batch(&messages_table_sql())?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS qa_chunks (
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
        CREATE INDEX IF NOT EXISTS idx_qa_chunks_session ON qa_chunks(session_id);",
    )?;

    create_generation_tracking(conn)?;

    conn.execute_batch(&vec_chunks_table_sql())?;

    conn.execute_batch(MESSAGES_VOCAB_SQL)?;

    migrate_message_rowid_range_if_needed(conn)?;
    migrate_vector_rowid_range_if_needed(conn)?;
    migrate_vectors_to_int8_if_needed(conn)?;

    Ok(())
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

pub(crate) fn vector_storage(conn: &Connection) -> Result<VectorStorage> {
    let definition = table_def(conn, "vec_chunks")?.unwrap_or_default();
    Ok(if definition.contains(INT8_VECTOR_COLUMN) {
        VectorStorage::Int8
    } else {
        VectorStorage::Float32
    })
}

struct StoredVector {
    rowid: i64,
    chunk_id: i64,
    sub_idx: Option<i64>,
    embedding: Vec<u8>,
}

fn float32_components(bytes: &[u8]) -> Result<Vec<f32>> {
    anyhow::ensure!(
        bytes.len() == EMBEDDING_DIMS * size_of::<f32>(),
        "a stored embedding holds {} bytes, not {EMBEDDING_DIMS} float32 values",
        bytes.len()
    );
    let (components, _) = bytes.as_chunks::<4>();
    Ok(components.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

fn migrate_vectors_to_int8_if_needed(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if vector_storage(&tx)? == VectorStorage::Int8 {
        tx.commit()?;
        return Ok(());
    }
    info("recall: storing embeddings as int8 to shrink the vector table; this runs once");
    let vectors: Vec<StoredVector> = {
        let mut stmt = tx.prepare("SELECT rowid, chunk_id, sub_idx, embedding FROM vec_chunks")?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get::<_, Vec<u8>>(3)?))
        })?;
        let mut vectors = Vec::new();
        for row in rows {
            let (rowid, chunk_id, sub_idx, float32) = row?;
            vectors.push(StoredVector {
                rowid,
                chunk_id,
                sub_idx,
                embedding: quantize_int8(&float32_components(&float32)?),
            });
        }
        vectors
    };
    tx.execute_batch("DROP TABLE vec_chunks;")?;
    tx.execute_batch(&vec_chunks_table_sql())?;
    {
        let mut insert = tx.prepare(
            "INSERT INTO vec_chunks (rowid, chunk_id, sub_idx, embedding) \
             VALUES (?1, ?2, ?3, vec_int8(?4))",
        )?;
        for v in &vectors {
            insert.execute(rusqlite::params![
                v.rowid,
                v.chunk_id,
                v.sub_idx,
                v.embedding
            ])?;
        }
    }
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
    Ok(conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?1",
            [name],
            |r| r.get(0),
        )
        .optional()?)
}

pub(crate) const EMPTY_MESSAGE_RANGE: (i64, i64) = (1, 0);

fn migrate_message_rowid_range_if_needed(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if table_def(&tx, "sessions")?.is_some_and(|sql| !sql.contains("message_rowid_lo")) {
        info("recall: recording where each session's messages are stored; this runs once");
        let (empty_lo, empty_hi) = EMPTY_MESSAGE_RANGE;
        tx.execute_batch(&format!(
            "ALTER TABLE sessions ADD COLUMN message_rowid_lo INTEGER;
             ALTER TABLE sessions ADD COLUMN message_rowid_hi INTEGER;
             DELETE FROM messages WHERE NOT EXISTS
                 (SELECT 1 FROM sessions s WHERE s.session_id = messages.session_id);
             UPDATE sessions SET message_rowid_lo = r.lo, message_rowid_hi = r.hi
                 FROM (SELECT session_id, min(rowid) AS lo, max(rowid) AS hi
                       FROM messages GROUP BY session_id) AS r
                 WHERE r.session_id = sessions.session_id;
             UPDATE sessions SET message_rowid_lo = {empty_lo}, message_rowid_hi = {empty_hi}
                 WHERE message_rowid_lo IS NULL;"
        ))?;
    }
    tx.commit()?;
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
    for rowid in lo..=hi {
        delete.execute(rusqlite::params![rowid, chunk_id])?;
    }
    Ok(())
}

pub(crate) enum ChunkRemoval<'a> {
    Session(&'a str),
    Unmatched(Vec<(i64, bool)>),
}

impl ChunkRemoval<'_> {
    pub(crate) fn execute(self, tx: &rusqlite::Transaction) -> Result<usize> {
        let ids;
        let (predicate, key, has_vectors) = match self {
            Self::Session(session) => ("session_id = ?1", session, true),
            Self::Unmatched(chunks) => {
                if chunks.is_empty() {
                    return Ok(0);
                }
                let has_vectors = chunks.iter().any(|&(_, embedded)| embedded);
                ids = serde_json::to_string(
                    &chunks.into_iter().map(|(id, _)| id).collect::<Vec<_>>(),
                )?;
                (
                    "id IN (SELECT value FROM json_each(?1))",
                    ids.as_str(),
                    has_vectors,
                )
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

pub(crate) fn is_contiguous_range(lo: i64, hi: i64, count: usize) -> bool {
    hi.checked_sub(lo)
        .and_then(|span| span.checked_add(1))
        .and_then(|len| usize::try_from(len).ok())
        == Some(count)
}

fn migrate_vector_rowid_range_if_needed(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if table_def(&tx, "qa_chunks")?.is_some_and(|sql| !sql.contains("vec_rowid_lo")) {
        info("recall: recording where each chunk's embeddings are stored; this runs once");
        tx.execute_batch(
            "ALTER TABLE qa_chunks ADD COLUMN vec_rowid_lo INTEGER;
             ALTER TABLE qa_chunks ADD COLUMN vec_rowid_hi INTEGER;",
        )?;
        let mut rowids: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
        {
            let mut stmt = tx.prepare("SELECT rowid, chunk_id FROM vec_chunks")?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)))?;
            for row in rows {
                let (rowid, chunk_id) = row?;
                rowids.entry(chunk_id).or_default().push(rowid);
            }
        }
        let mut chunk_exists =
            tx.prepare("SELECT EXISTS(SELECT 1 FROM qa_chunks WHERE id = ?1)")?;
        let mut record =
            tx.prepare("UPDATE qa_chunks SET vec_rowid_lo = ?1, vec_rowid_hi = ?2 WHERE id = ?3")?;
        let mut delete = tx.prepare(DELETE_CHUNK_VECTOR)?;
        for (chunk_id, rowids) in rowids {
            if !chunk_exists.query_row([chunk_id], |r| r.get::<_, bool>(0))? {
                continue;
            }
            let (Some(&lo), Some(&hi)) = (rowids.iter().min(), rowids.iter().max()) else {
                continue;
            };
            if is_contiguous_range(lo, hi, rowids.len()) {
                record.execute(rusqlite::params![lo, hi, chunk_id])?;
            } else {
                for rowid in rowids {
                    delete.execute(rusqlite::params![rowid, chunk_id])?;
                }
            }
        }
    }
    tx.commit()?;
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Compaction {
    WalEmptied,
    WalStillRead,
}

pub(crate) fn compact(conn: &Connection) -> Result<Compaction> {
    conn.execute_batch("VACUUM")?;
    let busy: i64 = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get(0))?;
    Ok(if busy == 0 {
        Compaction::WalEmptied
    } else {
        Compaction::WalStillRead
    })
}

pub(crate) fn open_existing_db(path: &Path) -> Result<Connection> {
    ensure_sqlite_vec()?;
    let mut flags = OpenFlags::default();
    flags.remove(OpenFlags::SQLITE_OPEN_CREATE);
    let conn = Connection::open_with_flags(path, flags)?;
    conn.busy_timeout(Duration::from_secs(30))?;
    Ok(conn)
}

const ORPHAN_EMBEDDINGS: &str = "FROM vec_chunks WHERE chunk_id NOT IN (SELECT id FROM qa_chunks)";

pub(crate) fn count_orphan_embeddings(conn: &Connection) -> Result<i64> {
    Ok(
        conn.query_row(&format!("SELECT COUNT(*) {ORPHAN_EMBEDDINGS}"), [], |r| {
            r.get(0)
        })?,
    )
}

pub(crate) fn fix_orphan_embeddings(conn: &Connection) -> Result<usize> {
    Ok(conn.execute(&format!("DELETE {ORPHAN_EMBEDDINGS}"), [])?)
}

#[cfg(test)]
pub(crate) fn setup_test_db() -> (tempfile::TempDir, Connection) {
    let dir = tempfile::TempDir::new().unwrap();
    let db_path = dir.path().join("test.db");
    let conn = open_db(&db_path).unwrap();
    (dir, conn)
}

#[cfg(test)]
pub(crate) fn seed_session(conn: &Connection, session_id: &str) {
    conn.execute(
        "INSERT INTO sessions (session_id, source, file_path, project, slug, timestamp, mtime) VALUES (?1, 'claude', '/f', '/p', 'slug', 0, 0.0)",
        [session_id],
    )
    .unwrap();
}

#[cfg(test)]
pub(crate) fn seed_session_file(conn: &Connection, session_id: &str, path: &str) {
    conn.execute(
        "INSERT INTO session_files (session_id, path) VALUES (?1, ?2)",
        [session_id, path],
    )
    .unwrap();
}

#[cfg(test)]
pub(crate) const CHUNK_ROWS: &str = "SELECT json_array(id, session_id, content, timestamp, \
     src_rowid_lo, src_rowid_hi, generation) FROM qa_chunks ORDER BY id";

#[cfg(test)]
pub(crate) fn collect_strings(conn: &Connection, sql: &str) -> Vec<String> {
    let mut stmt = conn.prepare(sql).unwrap();
    let rows = stmt.query_map([], |r| r.get::<_, String>(0)).unwrap();
    rows.map(Result::unwrap).collect()
}

#[cfg(test)]
pub(crate) fn seed_chunk(conn: &Connection, id: i64, content: &str) {
    conn.execute(
        "INSERT INTO qa_chunks (id, session_id, content, timestamp) VALUES (?1, 's1', ?2, 0)",
        rusqlite::params![id, content],
    )
    .unwrap();
}

#[cfg(test)]
pub(crate) fn seed_chunk_vector(conn: &Connection, chunk_id: i64, sub_idx: i64, embedding: &[f32]) {
    conn.execute(
        "INSERT INTO vec_chunks (chunk_id, sub_idx, embedding) VALUES (?1, ?2, vec_int8(?3))",
        rusqlite::params![chunk_id, sub_idx, quantize_int8(embedding)],
    )
    .unwrap();
    conn.execute(
        "UPDATE qa_chunks SET vec_rowid_lo = coalesce(vec_rowid_lo, ?1), vec_rowid_hi = ?1 \
         WHERE id = ?2",
        rusqlite::params![conn.last_insert_rowid(), chunk_id],
    )
    .unwrap();
}

#[cfg(test)]
pub(crate) fn replace_with_float32_vectors(conn: &Connection) {
    conn.execute_batch(&format!(
        "DROP TABLE vec_chunks;
         CREATE VIRTUAL TABLE vec_chunks USING vec0(
             embedding FLOAT[{EMBEDDING_DIMS}],
             +chunk_id INTEGER,
             +sub_idx INTEGER
         );"
    ))
    .unwrap();
}

#[cfg(test)]
mod tests;
