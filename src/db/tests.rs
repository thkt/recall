use super::*;
use crate::embedder::{INT8_SCALE, f32_as_bytes, pending_count, quantize_int8};
use rusqlite::types::{Type, Value};
use std::fs;
use tempfile::NamedTempFile;

#[test]
fn opening_a_fresh_index_is_idempotent_and_removes_an_obsolete_project_index() {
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
    let indexes =
        "SELECT name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL ORDER BY name";
    let expected = ["idx_qa_chunks_session", "idx_sessions_timestamp"];
    assert_eq!(collect_strings(&conn, indexes), expected);
    assert_eq!(schema_state(&conn).unwrap(), SchemaState::Current);
    assert!(
        table_def(&conn, "vec_chunks")
            .unwrap()
            .unwrap()
            .contains("embedding INT8[768]")
    );
    assert_eq!(vector_storage(&conn).unwrap(), VectorStorage::Int8);
    let fresh = schema_snapshot(&conn);
    drop(conn);

    let conn = open_db(tmp.path()).unwrap();
    assert_eq!(schema_snapshot(&conn), fresh);
    conn.execute_batch("CREATE INDEX idx_sessions_project ON sessions(project)")
        .unwrap();
    drop(conn);
    assert_eq!(
        collect_strings(&open_db(tmp.path()).unwrap(), indexes),
        expected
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
fn old_indexes_recover_message_owners_and_keep_their_rows_and_chunks_on_reopen() {
    for v0_14 in [true, false] {
        let tmp = NamedTempFile::new().unwrap();
        let conn = if v0_14 {
            open_v0_14_index(tmp.path())
        } else {
            let conn = open_db(tmp.path()).unwrap();
            conn.execute_batch(
                "ALTER TABLE sessions DROP COLUMN message_rowid_lo;
                 ALTER TABLE sessions DROP COLUMN message_rowid_hi;",
            )
            .unwrap();
            conn
        };
        conn.execute_batch(
            "INSERT INTO sessions (session_id) VALUES ('a'), ('b'), ('quiet');
             INSERT INTO messages (rowid, session_id, role, text) VALUES
                 (1, 'a', 'user', 'a first'), (2, 'b', 'user', 'b only'),
                 (3, 'gone', 'user', 'no session'), (4, 'a', 'assistant', 'a last');
             INSERT INTO qa_chunks (id, session_id, content) VALUES (1, 'a', 'kept chunk');",
        )
        .unwrap();
        drop(conn);
        let conn = open_db(tmp.path()).unwrap();
        assert_eq!(schema_state(&conn).unwrap(), SchemaState::Current);
        let added_columns =
            "SELECT group_concat(name) FROM pragma_table_info('sessions') WHERE name LIKE '%rowid%'
             UNION ALL
             SELECT group_concat(name) FROM pragma_table_info('qa_chunks') WHERE name LIKE 'vec_rowid%'";
        assert_eq!(
            collect_strings(&conn, added_columns),
            [
                "message_rowid_lo,message_rowid_hi",
                "vec_rowid_lo,vec_rowid_hi"
            ]
        );
        assert_eq!(
            collect_strings(
                &conn,
                "SELECT json_array(session_id, message_rowid_lo, message_rowid_hi)
                 FROM sessions ORDER BY session_id"
            ),
            [r#"["a",1,4]"#, r#"["b",2,2]"#, r#"["quiet",1,0]"#]
        );
        assert_eq!(
            collect_strings(&conn, "SELECT text FROM messages ORDER BY rowid"),
            ["a first", "b only", "a last"]
        );
        assert_eq!(
            collect_strings(
                &conn,
                "SELECT json_array(content, vec_rowid_lo, vec_rowid_hi) FROM qa_chunks"
            ),
            [r#"["kept chunk",null,null]"#]
        );
        assert_eq!(
            collect_strings(
                &conn,
                "SELECT name FROM sqlite_master WHERE type = 'trigger' ORDER BY name"
            ),
            ["qa_chunks_insert_generation"]
        );
        let conn = reopen_migrated_index(conn, tmp.path());
        assert_eq!(
            collect_strings(
                &conn,
                "SELECT text FROM messages WHERE messages MATCH 'first'"
            ),
            ["a first"]
        );
    }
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

fn embeddings(conn: &Connection) -> Vec<(i64, i64, Option<i64>, Value)> {
    conn.prepare("SELECT rowid, chunk_id, sub_idx, embedding FROM vec_chunks ORDER BY rowid")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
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

pub(crate) fn open_v0_14_index(path: &Path) -> Connection {
    build_index(path, SESSIONS_V0_14, CHUNKS_V0_14, SUPPORT_TABLES_V0_14)
}

fn build_index(path: &Path, sessions: &str, chunks: &str, support: &str) -> Connection {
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
    conn
}

#[test]
fn schema_markers_distinguish_unsupported_incomplete_and_current_indexes() {
    let tmp = NamedTempFile::new().unwrap();
    let mut conn = open_v0_14_index(tmp.path());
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

#[test]
fn opening_a_v0_13_index_for_writing_is_refused_and_leaves_its_schema_rows_and_journal_mode_as_they_were()
 {
    let tmp = NamedTempFile::new().unwrap();
    build_index(
        tmp.path(),
        SESSIONS_V0_13,
        CHUNKS_V0_13,
        "INSERT INTO sessions (session_id) VALUES ('s1');",
    );
    let contents = |conn: &Connection| {
        (
            schema_snapshot(conn),
            collect_strings(conn, "SELECT session_id FROM sessions"),
            collect_strings(conn, "PRAGMA journal_mode"),
        )
    };
    let before = contents(&Connection::open(tmp.path()).unwrap());
    assert_eq!(before.1, ["s1"]);
    assert_eq!(before.2, ["delete"]);
    assert!(open_db(tmp.path()).is_err());
    assert_eq!(contents(&Connection::open(tmp.path()).unwrap()), before);
    assert_eq!(contents(&open_existing_db(tmp.path()).unwrap()), before);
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

fn reopen_migrated_index(conn: Connection, path: &Path) -> Connection {
    let snapshot = |db: &Connection| {
        (
            schema_snapshot(db),
            collect_strings(db, VECTOR_RANGES),
            embeddings(db),
        )
    };
    let before = snapshot(&conn);
    drop(conn);
    let reopened = open_db(path).unwrap();
    assert_eq!(snapshot(&reopened), before);
    reopened
}

#[test]
fn upgrading_int8_ranges_keeps_contiguous_and_orphan_vectors_and_requeues_gapped_owners() {
    let tmp = NamedTempFile::new().unwrap();
    let mut conn = open_db(tmp.path()).unwrap();
    seed_session(&conn, "s1");
    for id in 1..=4 {
        seed_chunk(&conn, id, "stored chunk");
    }
    let rows = [
        (41, 1, 0, 0_u8),
        (42, 1, 1, 25),
        (50, 2, 0, 30),
        (51, 3, 0, 1),
        (52, 2, 1, 35),
        (88, 99, 0, 40),
        (89, 4, 0, 45),
        (90, 99, 1, 50),
    ];
    for (rowid, owner, sub, level) in rows {
        conn.execute(
            "INSERT INTO vec_chunks (rowid, chunk_id, sub_idx, embedding)
             VALUES (?1, ?2, ?3, vec_int8(?4))",
            rusqlite::params![rowid, owner, sub, vec![level; EMBEDDING_DIMS]],
        )
        .unwrap();
    }
    let check_nearest = |conn: &Connection| {
        let nearest = format!(
            "SELECT json_array(c.id, v.rowid, v.distance = 0) FROM qa_chunks c
           JOIN (SELECT rowid, chunk_id, distance FROM vec_chunks
                 WHERE embedding MATCH vec_int8(zeroblob({EMBEDDING_DIMS}))
                 ORDER BY distance LIMIT 2) v ON c.id = v.chunk_id ORDER BY v.distance"
        );
        assert_eq!(collect_strings(conn, &nearest), ["[1,41,1]", "[3,51,0]"]);
    };
    let mut kept = embeddings(&conn);
    kept.retain(|&(_, owner, _, _)| owner != 2);
    assert_eq!(kept.len(), 6);
    check_nearest(&conn);
    conn.execute_batch(
        "ALTER TABLE qa_chunks DROP COLUMN vec_rowid_lo;
         ALTER TABLE qa_chunks DROP COLUMN vec_rowid_hi;",
    )
    .unwrap();
    conn.execute_batch(
        "CREATE TEMP TABLE vec_chunks AS SELECT rowid,
             CASE WHEN rowid=90 THEN x'ff' ELSE chunk_id END AS chunk_id FROM main.vec_chunks;
         CREATE TEMP TRIGGER early_update BEFORE UPDATE ON main.qa_chunks
             BEGIN SELECT RAISE(ABORT,'wrote before reading the last owner'); END;",
    )
    .unwrap();
    let before = schema_snapshot(&conn);
    let error = migrate_vector_rowid_range_if_needed(&mut conn).unwrap_err();
    assert!(
        matches!(error.downcast_ref::<rusqlite::Error>(),
        Some(rusqlite::Error::InvalidColumnType(1, name, Type::Blob)) if name == "chunk_id"),
        "{error}"
    );
    assert_eq!(schema_snapshot(&conn), before);
    drop(conn);
    let conn = open_db(tmp.path()).unwrap();
    assert_eq!(
        collect_strings(&conn, VECTOR_RANGES),
        ["[1,41,42]", "[2,null,null]", "[3,51,51]", "[4,89,89]"]
    );
    assert_eq!(embeddings(&conn), kept);
    assert_eq!(pending_count(&conn).unwrap(), 1);

    check_nearest(&conn);
    reopen_migrated_index(conn, tmp.path());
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

#[test]
fn migrating_float32_embeddings_preserves_ids_ranges_and_bytes_on_reopen() {
    let tmp = NamedTempFile::new().unwrap();
    let conn = open_db(tmp.path()).unwrap();
    seed_session(&conn, "s1");
    for (id, content) in [(1, "two vectors"), (2, "one vector"), (3, "no sub index")] {
        seed_chunk(&conn, id, content);
    }
    replace_with_float32_vectors(&conn);
    let rows = [
        (
            5,
            1,
            Some(0),
            [0.1, -0.2, 0.375, -0.375],
            [30_i8, -60, 113, -113],
        ),
        (6, 1, Some(1), [0.5, -0.5, -0.0, 0.0001], [127, -127, 0, 0]),
        (
            9,
            2,
            Some(0),
            [-0.3877, 0.3877, 127.0 / 300.0, -0.001],
            [-116, 116, 127, 0],
        ),
        (
            12,
            3,
            None,
            [0.25, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
            [75, 127, -127, 0],
        ),
    ];
    for (rowid, chunk_id, sub_idx, components, _) in rows {
        conn.execute(
            "INSERT INTO vec_chunks (rowid, chunk_id, sub_idx, embedding) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![
                rowid,
                chunk_id,
                sub_idx,
                f32_as_bytes(&components.repeat(EMBEDDING_DIMS / 4))
            ],
        )
        .unwrap();
    }
    // An existing range can outlive a deleted first vector; conversion must keep its bounds.
    conn.execute_batch(
        "UPDATE qa_chunks SET vec_rowid_lo = 5, vec_rowid_hi = 6 WHERE id = 1;
         UPDATE qa_chunks SET vec_rowid_lo = 8, vec_rowid_hi = 9 WHERE id = 2;
         UPDATE qa_chunks SET vec_rowid_lo = 12, vec_rowid_hi = 12 WHERE id = 3;",
    )
    .unwrap();
    assert_eq!(vector_storage(&conn).unwrap(), VectorStorage::Float32);
    drop(conn);

    let mut conn = open_db(tmp.path()).unwrap();

    assert_eq!(vector_storage(&conn).unwrap(), VectorStorage::Int8);
    let expected = rows.map(|(rowid, owner, sub, _, levels)| {
        let bytes = levels.map(i8::cast_unsigned).repeat(EMBEDDING_DIMS / 4);
        (rowid, owner, sub, Value::Blob(bytes))
    });
    assert_eq!(embeddings(&conn), expected);
    assert_eq!(
        collect_strings(&conn, VECTOR_RANGES),
        ["[1,5,6]", "[2,8,9]", "[3,12,12]"]
    );

    let before_removal = (schema_snapshot(&conn), embeddings(&conn));
    let tx = conn.transaction().unwrap();
    ChunkRemoval::Session("s1").execute(&tx).unwrap();
    assert!(embeddings(&tx).is_empty());
    tx.rollback().unwrap();
    assert_eq!((schema_snapshot(&conn), embeddings(&conn)), before_removal);
    let mut reopened = reopen_migrated_index(conn, tmp.path());
    let tx = reopened.transaction().unwrap();
    ChunkRemoval::Session("s1").execute(&tx).unwrap();
    tx.commit().unwrap();
    drop(reopened);
    assert!(embeddings(&open_db(tmp.path()).unwrap()).is_empty());
}

#[test]
fn failed_vector_migration_preserves_the_original_table_and_all_its_rows() {
    ensure_sqlite_vec().unwrap();
    let size = EMBEDDING_DIMS * size_of::<f32>();
    for (value, conflict) in [
        (Value::Blob(vec![0; 3]), false),
        (Value::Text("invalid".into()), false),
        (Value::Integer(42), false),
        (Value::Real(1.25), false),
        (Value::Null, false),
        (Value::Blob(vec![0; size]), true),
    ] {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE vec_chunks(chunk_id INTEGER, sub_idx INTEGER, embedding BLOB)",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO vec_chunks VALUES (10,NULL,zeroblob(?)), (11,2,?)",
            rusqlite::params![i64::try_from(size).unwrap(), value],
        )
        .unwrap();
        if conflict {
            conn.execute_batch("CREATE TABLE vec_chunks_info(kept TEXT)")
                .unwrap();
        }
        let before = (schema_snapshot(&conn), embeddings(&conn));
        let error = migrate_vectors_to_int8_if_needed(&mut conn).unwrap_err();
        match value {
            Value::Blob(_) if conflict => assert!(error.to_string().contains("_info"), "{error}"),
            Value::Blob(_) => assert_eq!(
                error.to_string(),
                "a stored embedding holds 3 bytes, not 768 float32 values"
            ),
            _ => assert!(
                matches!(
                    error.downcast_ref::<rusqlite::Error>(),
                    Some(rusqlite::Error::InvalidColumnType(3, name, kind)) if name == "embedding" && *kind == value.data_type()
                ),
                "{error}"
            ),
        }
        assert_eq!((schema_snapshot(&conn), embeddings(&conn)), before);
    }
}
