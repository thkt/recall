use super::*;
use crate::embedder::{INT8_SCALE, f32_as_bytes, pending_count, quantize_int8};
use std::fs;
use tempfile::NamedTempFile;

#[test]
fn a_new_index_opens_with_empty_tables_its_two_indexes_and_the_current_schema() {
    let tmp = NamedTempFile::new().unwrap();
    let conn = open_db(tmp.path()).unwrap();

    assert_eq!(
        collect_strings(
            &conn,
            "SELECT json_array(
                 (SELECT COUNT(*) FROM sessions), (SELECT COUNT(*) FROM messages),
                 (SELECT COUNT(*) FROM qa_chunks), (SELECT COUNT(*) FROM vec_chunks),
                 (SELECT COUNT(*) FROM messages_vocab))"
        ),
        ["[0,0,0,0,0]"]
    );
    assert_eq!(
        collect_strings(
            &conn,
            "SELECT name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL ORDER BY name"
        ),
        ["idx_qa_chunks_session", "idx_sessions_timestamp"]
    );
    assert_eq!(schema_state(&conn).unwrap(), SchemaState::Current);
}

#[test]
fn opening_an_index_that_still_has_the_unused_project_index_drops_it() {
    let tmp = NamedTempFile::new().unwrap();
    drop(open_db(tmp.path()).unwrap());
    let earlier_release = Connection::open(tmp.path()).unwrap();
    earlier_release
        .execute_batch("CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project)")
        .unwrap();
    drop(earlier_release);

    let conn = open_db(tmp.path()).unwrap();

    assert_eq!(
        collect_strings(
            &conn,
            "SELECT name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL ORDER BY name"
        ),
        ["idx_qa_chunks_session", "idx_sessions_timestamp"]
    );
}

#[test]
fn an_opened_database_runs_the_pinned_sqlite_vec() {
    let tmp = NamedTempFile::new().unwrap();
    let conn = open_db(tmp.path()).unwrap();

    let version: String = conn
        .query_row("SELECT vec_version()", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        version, "v0.1.9",
        "sqlite-vec version changed — re-verify unsafe transmute ABI in ensure_sqlite_vec()"
    );
}

#[test]
fn opening_an_index_a_second_time_leaves_its_schema_unchanged() {
    let tmp = NamedTempFile::new().unwrap();
    let first = schema_snapshot(&open_db(tmp.path()).unwrap());

    let second = schema_snapshot(&open_db(tmp.path()).unwrap());

    assert_eq!(second, first);
}

#[test]
fn upgrading_an_index_without_message_ranges_stores_each_range_and_drops_messages_without_a_session()
 {
    let tmp = NamedTempFile::new().unwrap();
    let conn = open_db(tmp.path()).unwrap();
    conn.execute_batch(
        "INSERT INTO sessions (session_id) VALUES ('a'), ('b'), ('quiet');
         INSERT INTO messages (rowid, session_id, role, text) VALUES
             (1, 'a', 'user', 'a first'), (2, 'b', 'user', 'b only'),
             (3, 'gone', 'user', 'no session'), (4, 'a', 'assistant', 'a last');
         ALTER TABLE sessions DROP COLUMN message_rowid_lo;
         ALTER TABLE sessions DROP COLUMN message_rowid_hi;",
    )
    .unwrap();
    drop(conn);

    let conn = open_db(tmp.path()).unwrap();

    assert_eq!(
        collect_strings(
            &conn,
            "SELECT json_array(session_id, message_rowid_lo, message_rowid_hi) FROM sessions \
             ORDER BY session_id"
        ),
        [r#"["a",1,4]"#, r#"["b",2,2]"#, r#"["quiet",1,0]"#]
    );
    assert_eq!(
        collect_strings(&conn, "SELECT text FROM messages ORDER BY rowid"),
        ["a first", "b only", "a last"]
    );
    let upgraded = schema_snapshot(&conn);
    drop(conn);
    assert_eq!(schema_snapshot(&open_db(tmp.path()).unwrap()), upgraded);
}

fn schema_snapshot(conn: &Connection) -> (i64, Vec<String>) {
    (
        conn.query_row("PRAGMA schema_version", [], |r| r.get(0))
            .unwrap(),
        collect_strings(
            conn,
            "SELECT json_array(type, name, tbl_name, sql) FROM sqlite_master ORDER BY type, name",
        ),
    )
}

fn embeddings(conn: &Connection) -> Vec<(i64, i64, i64, Vec<u8>)> {
    conn.prepare("SELECT rowid, chunk_id, sub_idx, embedding FROM vec_chunks ORDER BY rowid")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

const SESSIONS_V0_14: &str = "session_id TEXT PRIMARY KEY, source TEXT, file_path TEXT, \
     project TEXT, slug TEXT, timestamp INTEGER, mtime REAL, file_size INTEGER, \
     session_type TEXT, files_scanned INTEGER, chunks_indexed INTEGER";
const CHUNKS_V0_14: &str = "id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, \
     content TEXT NOT NULL, timestamp INTEGER, src_rowid_lo INTEGER, src_rowid_hi INTEGER, \
     generation INTEGER NOT NULL DEFAULT 0";
const VECTORS_V0_14: &str = "+chunk_id INTEGER, +sub_idx INTEGER";
const SUPPORT_TABLES_V0_14: &str = "CREATE TABLE parse_diagnostics (
         file_path TEXT PRIMARY KEY, source TEXT NOT NULL,
         invalid_json_lines INTEGER NOT NULL DEFAULT 0,
         invalid_utf8_lines INTEGER NOT NULL DEFAULT 0,
         incomplete_tail_lines INTEGER NOT NULL DEFAULT 0,
         read_error INTEGER NOT NULL DEFAULT 0
     );
     CREATE TABLE qa_chunk_generation (
         singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
         value INTEGER NOT NULL CHECK (typeof(value) = 'integer' AND value >= 0)
     );
     INSERT INTO qa_chunk_generation VALUES (1, 0);
     CREATE TRIGGER qa_chunks_insert_generation AFTER INSERT ON qa_chunks BEGIN
         UPDATE qa_chunk_generation SET value = value + 1 WHERE singleton = 1;
         UPDATE qa_chunks SET generation = (SELECT value FROM qa_chunk_generation)
         WHERE id = NEW.id;
     END;
     CREATE TRIGGER qa_chunks_update_generation
     AFTER UPDATE OF id, session_id, content ON qa_chunks BEGIN
         UPDATE qa_chunk_generation SET value = value + 1 WHERE singleton = 1;
         UPDATE qa_chunks SET generation = (SELECT value FROM qa_chunk_generation)
         WHERE id = NEW.id;
     END;";

fn build_v0_14_index(path: &Path) {
    build_index(path, SESSIONS_V0_14, CHUNKS_V0_14, SUPPORT_TABLES_V0_14);
}

fn build_index(path: &Path, sessions: &str, chunks: &str, support: &str) {
    ensure_sqlite_vec().unwrap();
    let conn = Connection::open(path).unwrap();
    conn.execute_batch(&format!(
        "CREATE TABLE sessions ({sessions});
         CREATE VIRTUAL TABLE messages USING fts5(
             session_id UNINDEXED, role, text, tokenize='trigram'
         );
         CREATE TABLE qa_chunks ({chunks});
         CREATE VIRTUAL TABLE vec_chunks USING vec0(
             embedding FLOAT[{EMBEDDING_DIMS}], {VECTORS_V0_14}
         );
         CREATE VIRTUAL TABLE messages_vocab USING fts5vocab(messages, row);
         {support}"
    ))
    .unwrap();
}

#[test]
fn schema_markers_distinguish_unsupported_incomplete_and_current_indexes() {
    let tmp = NamedTempFile::new().unwrap();
    build_v0_14_index(tmp.path());
    let mut conn = Connection::open(tmp.path()).unwrap();
    assert_eq!(schema_state(&conn).unwrap(), SchemaState::Current);
    for (expected, changes) in [
        (
            SchemaState::Refused(Refusal::Unsupported),
            &[
                "ALTER TABLE sessions DROP COLUMN session_type",
                "ALTER TABLE sessions DROP COLUMN files_scanned",
                "ALTER TABLE sessions DROP COLUMN file_size",
                "ALTER TABLE sessions DROP COLUMN chunks_indexed",
                "DROP TABLE messages; CREATE VIRTUAL TABLE messages USING fts5(session_id UNINDEXED, role, text, tokenize='unicode61')",
                "ALTER TABLE qa_chunks ADD COLUMN chunk_hash TEXT",
                "ALTER TABLE qa_chunks DROP COLUMN src_rowid_lo",
                "ALTER TABLE qa_chunks RENAME COLUMN generation TO revision",
                "DROP TABLE vec_chunks; CREATE TABLE vec_chunks(chunk_id INTEGER, embedding BLOB)",
                "DROP TABLE sessions; DROP TABLE vec_chunks; CREATE TABLE vec_chunks(chunk_id INTEGER, embedding BLOB)",
                "DROP TABLE sessions; CREATE TABLE sessions(session_id TEXT PRIMARY KEY); DROP TABLE messages",
            ][..],
        ),
        (
            SchemaState::Refused(Refusal::Incomplete),
            &[
                "DROP TABLE messages",
                "DROP TABLE qa_chunks",
                "DROP TABLE vec_chunks",
                "DROP TABLE messages_vocab",
                "DROP TABLE parse_diagnostics",
                "DROP TABLE qa_chunk_generation",
            ],
        ),
        (SchemaState::Empty, &["DROP TABLE sessions"]),
    ] {
        for change in changes {
            let tx = conn.transaction().unwrap();
            tx.execute_batch(change).unwrap();
            assert_eq!(schema_state(&tx).unwrap(), expected, "{change}");
            tx.rollback().unwrap();
        }
    }
}

const SESSIONS_V0_13: &str = "session_id TEXT PRIMARY KEY, source TEXT, file_path TEXT, \
     project TEXT, slug TEXT, timestamp INTEGER, mtime REAL, session_type TEXT, \
     files_scanned INTEGER";
const CHUNKS_V0_13: &str = "id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, \
     content TEXT NOT NULL, timestamp INTEGER, src_rowid_lo INTEGER, src_rowid_hi INTEGER";

fn build_v0_13_index(path: &Path) {
    build_index(
        path,
        SESSIONS_V0_13,
        CHUNKS_V0_13,
        "INSERT INTO sessions (session_id) VALUES ('s1');",
    );
}

#[test]
fn opening_a_v0_13_index_for_writing_is_refused_and_leaves_its_schema_rows_and_journal_mode_as_they_were()
 {
    let tmp = NamedTempFile::new().unwrap();
    build_v0_13_index(tmp.path());
    let before = schema_snapshot(&Connection::open(tmp.path()).unwrap());

    assert!(open_db(tmp.path()).is_err());
    let conn = Connection::open(tmp.path()).unwrap();
    assert_eq!(schema_snapshot(&conn), before);
    assert_eq!(
        collect_strings(&conn, "SELECT session_id FROM sessions"),
        ["s1"]
    );
    assert_eq!(collect_strings(&conn, "PRAGMA journal_mode"), ["delete"]);
}

fn schema_object_names(conn: &Connection) -> Vec<String> {
    collect_strings(
        conn,
        "SELECT type || ' ' || name FROM sqlite_master ORDER BY type, name",
    )
}

#[test]
fn opening_an_index_whose_create_stopped_after_the_sessions_table_finishes_the_create() {
    let fresh = NamedTempFile::new().unwrap();
    let complete = schema_object_names(&open_db(fresh.path()).unwrap());
    let tmp = NamedTempFile::new().unwrap();
    let unfinished = Connection::open(tmp.path()).unwrap();
    unfinished
        .execute_batch(&format!(
            "CREATE TABLE sessions ({SESSIONS_V0_14}, message_rowid_lo INTEGER, \
             message_rowid_hi INTEGER)"
        ))
        .unwrap();
    assert_eq!(
        schema_state(&unfinished).unwrap(),
        SchemaState::Refused(Refusal::Incomplete)
    );
    drop(unfinished);

    let conn = open_db(tmp.path()).unwrap();

    assert_eq!(
        (schema_state(&conn).unwrap(), schema_object_names(&conn)),
        (SchemaState::Current, complete)
    );
}

#[test]
fn opening_a_v0_14_index_for_writing_adds_both_rowid_ranges_and_keeps_its_rows() {
    let tmp = NamedTempFile::new().unwrap();
    build_v0_14_index(tmp.path());
    let conn = Connection::open(tmp.path()).unwrap();
    seed_session(&conn, "s1");
    seed_chunk(&conn, 1, "kept chunk");
    drop(conn);

    let conn = open_db(tmp.path()).unwrap();

    assert_eq!(
        (
            schema_state(&conn).unwrap(),
            collect_strings(
                &conn,
                "SELECT name FROM pragma_table_info('sessions') WHERE name LIKE '%rowid%' \
                 UNION ALL \
                 SELECT name FROM pragma_table_info('qa_chunks') WHERE name LIKE 'vec_rowid%'"
            ),
            collect_strings(&conn, "SELECT session_id FROM sessions"),
            collect_strings(&conn, "SELECT content FROM qa_chunks"),
        ),
        (
            SchemaState::Current,
            vec![
                "message_rowid_lo".to_owned(),
                "message_rowid_hi".to_owned(),
                "vec_rowid_lo".to_owned(),
                "vec_rowid_hi".to_owned()
            ],
            vec!["s1".to_owned()],
            vec!["kept chunk".to_owned()]
        )
    );
}

#[test]
fn opening_an_index_that_still_has_the_update_generation_trigger_drops_it() {
    let tmp = NamedTempFile::new().unwrap();
    build_v0_14_index(tmp.path());

    let conn = open_db(tmp.path()).unwrap();

    assert_eq!(
        collect_strings(
            &conn,
            "SELECT name FROM sqlite_master WHERE type = 'trigger' ORDER BY name"
        ),
        ["qa_chunks_insert_generation"]
    );
}

#[test]
fn every_inserted_chunk_gets_the_next_generation_and_a_message_range_update_keeps_it() {
    let tmp = NamedTempFile::new().unwrap();
    let conn = open_db(tmp.path()).unwrap();
    seed_chunk(&conn, 1, "first");
    seed_chunk(&conn, 2, "second");

    conn.execute(
        "UPDATE qa_chunks SET src_rowid_lo = 1, src_rowid_hi = 2",
        [],
    )
    .unwrap();

    assert_eq!(
        collect_strings(&conn, CHUNK_ROWS),
        [
            r#"[1,"s1","first",0,1,2,1]"#,
            r#"[2,"s1","second",0,1,2,2]"#
        ]
    );
    conn.execute("DELETE FROM qa_chunks WHERE id = 2", [])
        .unwrap();
    seed_chunk(&conn, 2, "second");
    assert_eq!(
        collect_strings(&conn, CHUNK_ROWS),
        [
            r#"[1,"s1","first",0,1,2,1]"#,
            r#"[2,"s1","second",0,null,null,3]"#
        ]
    );
}

#[test]
fn a_database_without_a_sessions_table_has_an_empty_schema() {
    let tmp = NamedTempFile::new().unwrap();
    let conn = Connection::open(tmp.path()).unwrap();
    assert_eq!(schema_state(&conn).unwrap(), SchemaState::Empty);
}

#[test]
fn opening_an_existing_index_for_writing_leaves_its_schema_and_journal_mode_as_they_were() {
    let tmp = NamedTempFile::new().unwrap();
    build_v0_13_index(tmp.path());
    let before = schema_snapshot(&Connection::open(tmp.path()).unwrap());

    let conn = open_existing_db(tmp.path()).unwrap();

    assert_eq!(
        (
            schema_snapshot(&conn),
            conn.query_row("PRAGMA journal_mode", [], |r| r.get::<_, String>(0))
                .unwrap()
        ),
        (before, "delete".to_owned())
    );
}

#[test]
fn opening_a_missing_index_for_writing_fails_without_creating_any_file() {
    let dir = tempfile::TempDir::new().unwrap();
    let missing = dir.path().join("nope.db");

    open_existing_db(&missing).unwrap_err();

    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
}

#[test]
fn deleting_one_chunk_vector_reads_only_the_row_with_that_rowid() {
    let (_dir, conn) = setup_test_db();

    let plan: Vec<String> = conn
        .prepare(&format!("EXPLAIN QUERY PLAN {DELETE_CHUNK_VECTOR}"))
        .unwrap()
        .query_map([1, 1], |r| r.get("detail"))
        .unwrap()
        .map(Result::unwrap)
        .collect();

    assert!(
        plan.iter()
            .any(|d| d.contains("vec_chunks VIRTUAL TABLE INDEX")),
        "{plan:?}"
    );
    assert!(!plan.iter().any(|d| d.contains("INDEX 0:")), "{plan:?}");
}

const VECTOR_RANGES: &str =
    "SELECT json_array(id, vec_rowid_lo, vec_rowid_hi) FROM qa_chunks ORDER BY id";

#[test]
fn upgrading_an_index_without_vector_ranges_stores_each_range_and_returns_gapped_chunks_to_inference()
 {
    let tmp = NamedTempFile::new().unwrap();
    let conn = open_db(tmp.path()).unwrap();
    seed_session(&conn, "s1");
    for (id, content) in [
        (1, "two vectors"),
        (2, "split vectors"),
        (3, "between"),
        (4, "inside the orphan"),
    ] {
        seed_chunk(&conn, id, content);
    }
    let emb = quantize_int8(&[0.1f32; EMBEDDING_DIMS]);
    for (rowid, chunk_id, sub_idx) in [
        (1, 1, 0),
        (2, 1, 1),
        (3, 2, 0),
        (4, 3, 0),
        (5, 2, 1),
        (6, 99, 0),
        (7, 4, 0),
        (8, 99, 1),
    ] {
        conn.execute(
            "INSERT INTO vec_chunks (rowid, chunk_id, sub_idx, embedding) \
             VALUES (?1, ?2, ?3, vec_int8(?4))",
            rusqlite::params![rowid, chunk_id, sub_idx, emb],
        )
        .unwrap();
    }
    conn.execute_batch(
        "ALTER TABLE qa_chunks DROP COLUMN vec_rowid_lo;
         ALTER TABLE qa_chunks DROP COLUMN vec_rowid_hi;",
    )
    .unwrap();
    drop(conn);

    let conn = open_db(tmp.path()).unwrap();

    assert_eq!(
        collect_strings(&conn, VECTOR_RANGES),
        ["[1,1,2]", "[2,null,null]", "[3,4,4]", "[4,7,7]"]
    );
    assert_eq!(
        collect_strings(
            &conn,
            "SELECT json_array(rowid, chunk_id) FROM vec_chunks ORDER BY rowid"
        ),
        ["[1,1]", "[2,1]", "[4,3]", "[6,99]", "[7,4]", "[8,99]"]
    );
    assert_eq!(pending_count(&conn).unwrap(), 1);
    let (schema, ranges, vectors) = (
        schema_snapshot(&conn),
        collect_strings(&conn, VECTOR_RANGES),
        embeddings(&conn),
    );
    drop(conn);

    let reopened = open_db(tmp.path()).unwrap();

    assert_eq!(
        (
            schema_snapshot(&reopened),
            collect_strings(&reopened, VECTOR_RANGES),
            embeddings(&reopened)
        ),
        (schema, ranges, vectors)
    );
}

fn distinct_vector_of(id: i64) -> Vec<f32> {
    let mut vector = vec![0.0f32; EMBEDDING_DIMS];
    vector[0] = (id % 128) as f32 / INT8_SCALE;
    vector[1] = (id / 128 * 5) as f32 / INT8_SCALE;
    vector
}

fn nearest_chunk_ids(conn: &Connection, id: i64) -> Vec<i64> {
    let mut stmt = conn
        .prepare(
            "SELECT chunk_id FROM vec_chunks WHERE embedding MATCH vec_int8(?1) AND k = 20 \
             ORDER BY distance",
        )
        .unwrap();
    stmt.query_map([quantize_int8(&distinct_vector_of(id))], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

#[test]
fn compacting_an_index_whose_middle_vector_block_was_removed_keeps_every_vector_on_its_chunk() {
    let tmp = NamedTempFile::new().unwrap();
    let mut conn = open_db(tmp.path()).unwrap();
    let tx = conn.transaction().unwrap();
    for id in 1..=3072_i64 {
        seed_chunk(&tx, id, &format!("chunk {id}"));
        seed_chunk_vector(&tx, id, 0, &distinct_vector_of(id));
    }
    tx.execute(
        "DELETE FROM vec_chunks WHERE chunk_id BETWEEN 1025 AND 2048",
        [],
    )
    .unwrap();
    tx.commit().unwrap();
    let block_rowids = "SELECT json_group_array(rowid) FROM vec_chunks_vector_chunks00";
    assert_eq!(
        collect_strings(&conn, block_rowids),
        ["[1,3]"],
        "the fixture must leave a gap in the vector block rowids"
    );
    let targets = [10, 2049, 3000];
    let before: Vec<Vec<i64>> = targets
        .iter()
        .map(|&t| nearest_chunk_ids(&conn, t))
        .collect();

    assert_eq!(compact(&conn).unwrap(), Compaction::WalEmptied);

    assert_eq!(collect_strings(&conn, block_rowids), ["[1,3]"]);
    let diverged: i64 = conn
        .query_row(
            "SELECT count(*) FROM vec_chunks_vector_chunks00 WHERE _rowid_ <> rowid",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(diverged, 0);
    let after: Vec<Vec<i64>> = targets
        .iter()
        .map(|&t| nearest_chunk_ids(&conn, t))
        .collect();
    assert_eq!(after, before);
    assert_eq!(after.iter().map(|ids| ids[0]).collect::<Vec<_>>(), targets);
}

fn vector_with(components: &[f32]) -> Vec<f32> {
    let mut vector = vec![0.0f32; EMBEDDING_DIMS];
    vector[..components.len()].copy_from_slice(components);
    vector
}

fn leading_levels(conn: &Connection, rowid: i64, count: usize) -> Vec<i8> {
    let bytes: Vec<u8> = conn
        .query_row(
            "SELECT embedding FROM vec_chunks WHERE rowid = ?1",
            [rowid],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(bytes.len(), EMBEDDING_DIMS);
    bytes[..count].iter().map(|b| b.cast_signed()).collect()
}

#[test]
fn the_bundled_sqlite_stores_int8_vectors_at_a_given_rowid_and_finds_them_by_nearest_distance() {
    let tmp = NamedTempFile::new().unwrap();
    let conn = open_db(tmp.path()).unwrap();
    seed_session(&conn, "s1");
    seed_chunk(&conn, 1, "near");
    seed_chunk(&conn, 2, "far");
    for (rowid, chunk_id, vector) in [
        (41, 1, vector_with(&[0.3, 0.1])),
        (97, 2, vector_with(&[-0.3, -0.1])),
    ] {
        conn.execute(
            "INSERT INTO vec_chunks (rowid, chunk_id, sub_idx, embedding) \
             VALUES (?1, ?2, 0, vec_int8(?3))",
            rusqlite::params![rowid, chunk_id, quantize_int8(&vector)],
        )
        .unwrap();
    }

    let mut stmt = conn
        .prepare(
            "SELECT c.id, v.rowid, v.distance FROM qa_chunks c \
             JOIN ( \
                 SELECT rowid, chunk_id, distance FROM vec_chunks \
                 WHERE embedding MATCH vec_int8(?) \
                 ORDER BY distance \
                 LIMIT ? \
             ) v ON c.id = v.chunk_id \
             ORDER BY v.distance",
        )
        .unwrap();
    let hits: Vec<(i64, i64, f64)> = stmt
        .query_map(
            rusqlite::params![quantize_int8(&vector_with(&[0.3, 0.1])), 10],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .unwrap()
        .map(Result::unwrap)
        .collect();

    assert_eq!(
        hits.iter()
            .map(|&(id, rowid, _)| (id, rowid))
            .collect::<Vec<_>>(),
        [(1, 41), (2, 97)]
    );
    assert_eq!(hits[0].2, 0.0);
}

#[test]
fn a_new_index_stores_embeddings_as_768_int8_components() {
    let tmp = NamedTempFile::new().unwrap();
    let conn = open_db(tmp.path()).unwrap();

    let definition = table_def(&conn, "vec_chunks").unwrap().unwrap();

    assert!(
        definition.contains("embedding INT8[768]"),
        "unexpected vec_chunks definition: {definition}"
    );
    assert_eq!(vector_storage(&conn).unwrap(), VectorStorage::Int8);
}

fn index_with_float32_vectors(path: &Path) {
    let conn = open_db(path).unwrap();
    seed_session(&conn, "s1");
    for (id, content) in [(1, "two vectors"), (2, "one vector"), (3, "no sub index")] {
        seed_chunk(&conn, id, content);
    }
    replace_with_float32_vectors(&conn);
    for (rowid, chunk_id, sub_idx, components) in [
        (5, 1, Some(0), vec![0.1, -0.2, 0.375, -0.375]),
        (6, 1, Some(1), vec![0.5, -0.5, 0.0, 0.0001]),
        (9, 2, Some(0), vec![-0.3877, 0.3877, 127.0 / 300.0, -0.001]),
        (12, 3, None, vec![0.25, 0.0, 0.0, 0.0]),
    ] {
        conn.execute(
            "INSERT INTO vec_chunks (rowid, chunk_id, sub_idx, embedding) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![
                rowid,
                chunk_id,
                sub_idx,
                f32_as_bytes(&vector_with(&components))
            ],
        )
        .unwrap();
    }
    conn.execute_batch(
        "UPDATE qa_chunks SET vec_rowid_lo = 5, vec_rowid_hi = 6 WHERE id = 1;
         UPDATE qa_chunks SET vec_rowid_lo = 9, vec_rowid_hi = 9 WHERE id = 2;
         UPDATE qa_chunks SET vec_rowid_lo = 12, vec_rowid_hi = 12 WHERE id = 3;",
    )
    .unwrap();
    assert_eq!(vector_storage(&conn).unwrap(), VectorStorage::Float32);
}

const VECTOR_IDENTITIES: &str =
    "SELECT json_array(rowid, chunk_id, sub_idx) FROM vec_chunks ORDER BY rowid";

#[test]
fn opening_an_index_with_float32_embeddings_for_writing_stores_each_one_as_int8_in_place() {
    let tmp = NamedTempFile::new().unwrap();
    index_with_float32_vectors(tmp.path());

    let conn = open_db(tmp.path()).unwrap();

    assert_eq!(vector_storage(&conn).unwrap(), VectorStorage::Int8);
    assert_eq!(
        collect_strings(&conn, VECTOR_IDENTITIES),
        ["[5,1,0]", "[6,1,1]", "[9,2,0]", "[12,3,null]"]
    );
    assert_eq!(leading_levels(&conn, 5, 4), [30, -60, 113, -113]);
    assert_eq!(leading_levels(&conn, 6, 4), [127, -127, 0, 0]);
    assert_eq!(leading_levels(&conn, 9, 4), [-116, 116, 127, 0]);
    assert_eq!(leading_levels(&conn, 12, 4), [75, 0, 0, 0]);
    assert_eq!(
        collect_strings(&conn, VECTOR_RANGES),
        ["[1,5,6]", "[2,9,9]", "[3,12,12]"]
    );
}

#[test]
fn reopening_a_migrated_index_for_writing_runs_no_ddl_and_keeps_every_embedding_byte() {
    let tmp = NamedTempFile::new().unwrap();
    index_with_float32_vectors(tmp.path());
    let migrated = open_db(tmp.path()).unwrap();
    let (schema, vectors) = (
        schema_snapshot(&migrated),
        embeddings_with_null_sub_idx(&migrated),
    );
    drop(migrated);

    let reopened = open_db(tmp.path()).unwrap();

    assert_eq!(
        (
            schema_snapshot(&reopened),
            embeddings_with_null_sub_idx(&reopened)
        ),
        (schema, vectors)
    );
}

fn embeddings_with_null_sub_idx(conn: &Connection) -> Vec<(i64, i64, Option<i64>, Vec<u8>)> {
    conn.prepare("SELECT rowid, chunk_id, sub_idx, embedding FROM vec_chunks ORDER BY rowid")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

#[test]
fn the_recorded_rowid_range_of_a_chunk_deletes_its_migrated_embeddings() {
    let tmp = NamedTempFile::new().unwrap();
    index_with_float32_vectors(tmp.path());
    let mut conn = open_db(tmp.path()).unwrap();
    assert_eq!(collect_strings(&conn, VECTOR_IDENTITIES).len(), 4);

    let tx = conn.transaction().unwrap();
    ChunkRemoval::Session("s1").execute(&tx).unwrap();
    tx.commit().unwrap();

    assert_eq!(
        collect_strings(&conn, VECTOR_IDENTITIES),
        Vec::<String>::new()
    );
}
