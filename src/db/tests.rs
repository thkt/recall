use super::*;
use crate::embedder::{INT8_SCALE, quantize_int8};
use crate::test_support::TestSql as _;
use rusqlite::types::Value;
use std::fs;
use tempfile::NamedTempFile;

pub(crate) fn setup_test_db() -> (tempfile::TempDir, Connection) {
    let dir = tempfile::TempDir::new().unwrap();
    let db_path = dir.path().join("test.db");
    let conn = open_db(&db_path).unwrap();
    (dir, conn)
}

const CHUNK_ROWS: &str = "SELECT json_array(id, session_id, content, timestamp, \
     src_rowid_lo, src_rowid_hi, generation) FROM qa_chunks ORDER BY id";

#[test]
fn a_missing_path_becomes_an_empty_then_current_index_and_reopen_removes_obsolete_indexes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.db");
    open_existing_db(&path).unwrap_err();
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    assert_eq!(
        schema_state(&Connection::open(&path).unwrap()).unwrap(),
        SchemaState::Empty
    );
    let conn = open_db(&path).unwrap();
    let version: String = conn.scalar("SELECT vec_version()", []);
    assert_eq!(
        version, "v0.1.9",
        "sqlite-vec version changed — re-verify unsafe transmute ABI in ensure_sqlite_vec()"
    );
    conn.assert_strings(
        "SELECT json_array(
                 (SELECT COUNT(*) FROM sessions), (SELECT COUNT(*) FROM messages),
                 (SELECT COUNT(*) FROM qa_chunks), (SELECT COUNT(*) FROM vec_chunks),
                 (SELECT COUNT(*) FROM messages_vocab))",
        &["[0,0,0,0,0]"],
    );
    let indexes =
        "SELECT name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL ORDER BY name";
    let expected = [
        "idx_qa_chunks_pending",
        "idx_qa_chunks_session",
        "idx_sessions_timestamp",
    ];
    assert_eq!(conn.strings(indexes), expected);
    assert_eq!(schema_state(&conn).unwrap(), SchemaState::Current);
    assert_eq!(
        table_def(&conn, "vec_chunks").unwrap().unwrap(),
        "CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding INT8[512])"
    );
    conn.assert_strings(
        "SELECT json_array(type, \"notnull\", dflt_value) FROM pragma_table_info('qa_chunks') WHERE name = 'embedded'",
        &[r#"["INTEGER",1,"0"]"#],
    );
    let objects = "SELECT type || ' ' || name FROM sqlite_master ORDER BY type, name";
    let complete = conn.strings(objects);
    let fresh = schema_snapshot(&conn);
    drop(conn);

    let conn = open_db(&path).unwrap();
    assert_eq!(schema_snapshot(&conn), fresh);
    conn.batch("CREATE INDEX idx_sessions_project ON sessions(project)");
    drop(conn);
    assert_eq!(open_db(&path).unwrap().strings(indexes), expected);
    for name in ["sessions-only.db", "interrupted.db"] {
        let path = dir.path().join(name);
        let unfinished = Connection::open(&path).unwrap();
        if name == "interrupted.db" {
            unfinished.batch("CREATE TABLE messages_data(kept TEXT); INSERT INTO messages_data VALUES ('existing');");
            assert!(open_db(&path).is_err());
            unfinished.assert_strings("SELECT kept FROM messages_data", &["existing"]);
            assert!(table_def(&unfinished, "qa_chunks").unwrap().is_none());
            unfinished.batch("DROP TABLE messages_data");
        } else {
            unfinished.batch(SESSIONS_V0_14);
            unfinished.batch("ALTER TABLE sessions ADD COLUMN message_rowid_lo INTEGER; ALTER TABLE sessions ADD COLUMN message_rowid_hi INTEGER");
        }
        assert_eq!(
            schema_state(&unfinished).unwrap(),
            SchemaState::Refused(Refusal::Incomplete)
        );
        drop(unfinished);
        let recovered = open_db(&path).unwrap();
        assert_eq!(schema_state(&recovered).unwrap(), SchemaState::Current);
        assert_eq!(recovered.strings(objects), complete);
    }
}

#[test]
fn an_index_without_message_ranges_recovers_them_and_keeps_its_rows_and_chunks_on_reopen() {
    let tmp = NamedTempFile::new().unwrap();
    let conn = open_db(tmp.path()).unwrap();
    conn.drop_message_ranges();
    conn.batch(
        "INSERT INTO sessions (session_id) VALUES ('a'), ('b'), ('quiet');
         INSERT INTO messages (rowid, session_id, role, text) VALUES
             (1, 'a', 'user', 'a first'), (2, 'b', 'user', 'b only'),
             (3, 'gone', 'user', 'no session'), (4, 'a', 'assistant', 'a last');
         INSERT INTO qa_chunks (id, session_id, content) VALUES (1, 'a', 'kept chunk');",
    );
    drop(conn);
    let conn = open_db(tmp.path()).unwrap();
    assert_eq!(schema_state(&conn).unwrap(), SchemaState::Current);
    conn.assert_strings(
        "SELECT json_array(session_id, message_rowid_lo, message_rowid_hi)
             FROM sessions ORDER BY session_id",
        &[r#"["a",1,4]"#, r#"["b",2,2]"#, r#"["quiet",1,0]"#],
    );
    conn.assert_strings(
        "SELECT text FROM messages ORDER BY rowid",
        &["a first", "b only", "a last"],
    );
    conn.assert_strings(
        "SELECT json_array(content, embedded) FROM qa_chunks",
        &[r#"["kept chunk",0]"#],
    );
    conn.assert_strings(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' ORDER BY name",
        &["qa_chunks_insert_generation"],
    );
    conn.assert_strings(
        "SELECT sql FROM sqlite_master WHERE name = 'idx_qa_chunks_pending'",
        &["CREATE INDEX idx_qa_chunks_pending ON qa_chunks(id) WHERE embedded = 0"],
    );
    let before = (schema_snapshot(&conn), embeddings(&conn));
    drop(conn);
    let conn = open_db(tmp.path()).unwrap();
    assert_eq!((schema_snapshot(&conn), embeddings(&conn)), before);
    conn.assert_strings(
        "SELECT text FROM messages WHERE messages MATCH 'first'",
        &["a first"],
    );
}

fn schema_snapshot(conn: &Connection) -> (i64, Vec<String>) {
    (
        conn.scalar("PRAGMA schema_version", []),
        conn.strings(
            "SELECT json_array(type, name, tbl_name, sql) FROM sqlite_master ORDER BY type, name",
        ),
    )
}

pub(crate) fn embeddings(conn: &Connection) -> Vec<(i64, Value)> {
    read_tuples(
        conn,
        "SELECT rowid, embedding FROM vec_chunks ORDER BY rowid",
    )
    .unwrap()
}

pub(crate) const SESSIONS_V0_14: &str = "CREATE TABLE sessions (session_id TEXT PRIMARY KEY, source TEXT, file_path TEXT, \
     project TEXT, slug TEXT, timestamp INTEGER, mtime REAL, file_size INTEGER, \
     session_type TEXT, files_scanned INTEGER, chunks_indexed INTEGER)";
const CHUNKS_V0_14: &str = "id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, \
     content TEXT NOT NULL, timestamp INTEGER, src_rowid_lo INTEGER, src_rowid_hi INTEGER, \
     generation INTEGER NOT NULL DEFAULT 0";
const VECTOR_TABLE_V0_14: &str = "CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding FLOAT[768], +chunk_id INTEGER, +sub_idx INTEGER);";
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

const BEKKO_WITH_PREFIXES: &str =
    "9c0f62385acd2e15f312fb41a5619d8da289865e3cf47030f03158cc24ac1aa8";

pub(crate) const VECTOR_RANGE_FORMS: [(usize, Option<&str>); 4] = [
    (768, Some("embeddinggemma-300m")),
    (768, None),
    (512, Some(BEKKO_WITH_PREFIXES)),
    (512, None),
];

pub(crate) const VECTOR_RANGE_CONTENT: &str = "synthetic stored content";

pub(crate) fn seed_index_with_vector_ranges(
    path: &Path,
    (dims, fingerprint): (usize, Option<&str>),
) {
    let conn = open_index_with_vector_ranges(path, dims);
    conn.seed_session("s1");
    let row = conn.seed_message("s1", "user", VECTOR_RANGE_CONTENT);
    conn.run(
        "INSERT INTO qa_chunks (id, session_id, content, src_rowid_lo, src_rowid_hi, vec_rowid_lo, vec_rowid_hi)
         VALUES (1, 's1', ?1, ?2, ?2, 1, 1)",
        rusqlite::params![VECTOR_RANGE_CONTENT, row],
    );
    conn.run(
        "INSERT INTO vec_chunks (rowid, embedding, chunk_id, sub_idx) VALUES (1, vec_int8(?1), 1, 0)",
        [vec![1u8; dims]],
    );
    if let Some(fingerprint) = fingerprint {
        conn.batch("CREATE TABLE embedding_identity (singleton INTEGER PRIMARY KEY CHECK(singleton=1), fingerprint TEXT NOT NULL, manifest TEXT NOT NULL)");
        conn.run(
            "INSERT INTO embedding_identity VALUES (1, ?1, '{}')",
            [fingerprint],
        );
    }
}

fn open_index_with_vector_ranges(path: &Path, dims: usize) -> Connection {
    let conn = open_db(path).unwrap();
    conn.batch(&format!(
        "DROP INDEX idx_qa_chunks_pending;
         ALTER TABLE qa_chunks DROP COLUMN embedded;
         ALTER TABLE qa_chunks ADD COLUMN vec_rowid_lo INTEGER;
         ALTER TABLE qa_chunks ADD COLUMN vec_rowid_hi INTEGER;
         CREATE INDEX idx_qa_chunks_pending ON qa_chunks(id) WHERE vec_rowid_lo IS NULL;
         DROP TABLE vec_chunks;
         CREATE VIRTUAL TABLE vec_chunks USING vec0(
             embedding INT8[{dims}], +chunk_id INTEGER, +sub_idx INTEGER
         );"
    ));
    conn
}

pub(crate) fn open_v0_14_index(path: &Path) -> Connection {
    build_index(path, SESSIONS_V0_14, CHUNKS_V0_14, SUPPORT_TABLES_V0_14)
}

fn build_index(path: &Path, sessions: &str, chunks: &str, support: &str) -> Connection {
    ensure_sqlite_vec().unwrap();
    let conn = Connection::open(path).unwrap();
    conn.batch(&format!(
        "{sessions};
         CREATE VIRTUAL TABLE messages USING fts5(
             session_id UNINDEXED, role, text, tokenize='trigram'
         );
         CREATE TABLE qa_chunks ({chunks});
         {VECTOR_TABLE_V0_14}
         CREATE VIRTUAL TABLE messages_vocab USING fts5vocab(messages, row);
         {support}"
    ));
    conn
}

#[test]
fn schema_markers_distinguish_unsupported_earlier_vector_layout_incomplete_and_current_indexes() {
    let tmp = NamedTempFile::new().unwrap();
    let mut conn = open_v0_14_index(tmp.path());
    assert_eq!(
        schema_state(&conn).unwrap(),
        SchemaState::Refused(Refusal::VectorLayout)
    );
    conn.batch("ALTER TABLE qa_chunks ADD COLUMN embedded INTEGER NOT NULL DEFAULT 0");
    assert_eq!(schema_state(&conn).unwrap(), SchemaState::Current);
    for (expected, changes) in [
        (
            SchemaState::Refused(Refusal::Unsupported),
            &[
                "ALTER TABLE sessions DROP COLUMN session_type",
                "ALTER TABLE sessions DROP COLUMN file_size",
                "ALTER TABLE sessions DROP COLUMN chunks_indexed",
                "DROP TABLE messages; CREATE VIRTUAL TABLE messages USING fts5(session_id UNINDEXED, role, text, tokenize='unicode61')",
                "ALTER TABLE qa_chunks ADD COLUMN chunk_hash TEXT",
                "ALTER TABLE qa_chunks DROP COLUMN src_rowid_lo",
                "ALTER TABLE qa_chunks RENAME COLUMN generation TO revision",
                "DROP TABLE sessions; CREATE TABLE sessions(session_id TEXT PRIMARY KEY); DROP TABLE messages",
            ][..],
        ),
        (
            SchemaState::Refused(Refusal::VectorLayout),
            &[
                "ALTER TABLE qa_chunks DROP COLUMN embedded",
                "ALTER TABLE qa_chunks ADD COLUMN vec_rowid_lo INTEGER; ALTER TABLE qa_chunks ADD COLUMN vec_rowid_hi INTEGER",
                "ALTER TABLE qa_chunks DROP COLUMN embedded; ALTER TABLE qa_chunks ADD COLUMN vec_rowid_lo INTEGER",
                "ALTER TABLE sessions DROP COLUMN session_type; ALTER TABLE qa_chunks DROP COLUMN embedded",
                "ALTER TABLE sessions DROP COLUMN session_type; ALTER TABLE qa_chunks ADD COLUMN vec_rowid_lo INTEGER",
                "ALTER TABLE qa_chunks DROP COLUMN src_rowid_lo; ALTER TABLE qa_chunks DROP COLUMN embedded",
            ],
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
        (
            SchemaState::Current,
            &[
                "ALTER TABLE qa_chunks RENAME COLUMN generation TO old_generation",
                "ALTER TABLE sessions DROP COLUMN files_scanned",
                "DROP TABLE vec_chunks; CREATE TABLE vec_chunks(chunk_id INTEGER, embedding BLOB)",
            ],
        ),
    ] {
        for change in changes {
            let tx = conn.transaction().unwrap();
            tx.batch(change);
            assert_eq!(schema_state(&tx).unwrap(), expected, "{change}");
            tx.rollback().unwrap();
        }
    }
}

const SESSIONS_V0_13: &str = "CREATE TABLE sessions (session_id TEXT PRIMARY KEY, source TEXT, file_path TEXT, \
     project TEXT, slug TEXT, timestamp INTEGER, mtime REAL, session_type TEXT, \
     files_scanned INTEGER)";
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
            conn.strings("SELECT session_id FROM sessions"),
            conn.strings("PRAGMA journal_mode"),
        )
    };
    let before = contents(&Connection::open(tmp.path()).unwrap());
    assert_eq!(before.1, ["s1"]);
    assert_eq!(before.2, ["delete"]);
    assert!(open_db(tmp.path()).is_err());
    assert_eq!(contents(&Connection::open(tmp.path()).unwrap()), before);
    assert_eq!(contents(&open_existing_db(tmp.path()).unwrap()), before);
}

#[test]
fn every_inserted_chunk_gets_the_next_generation_and_a_message_range_update_keeps_it() {
    let (_dir, conn) = setup_test_db();
    conn.seed_chunk(1, "first");
    conn.seed_chunk(2, "second");

    conn.batch("UPDATE qa_chunks SET src_rowid_lo = 1, src_rowid_hi = 2");

    let first = r#"[1,"s1","first",0,1,2,1]"#;
    let second = r#"[2,"s1","second",0,1,2,2]"#;
    let replacement = r#"[2,"s1","second",0,null,null,3]"#;
    conn.assert_strings(CHUNK_ROWS, &[first, second]);
    conn.batch("DELETE FROM qa_chunks WHERE id = 2");
    conn.seed_chunk(2, "second");
    conn.assert_strings(CHUNK_ROWS, &[first, replacement]);

    conn.run("UPDATE qa_chunk_generation SET value = ?", [i64::MAX]);
    let failure = conn
        .execute(
            "INSERT INTO qa_chunks (session_id, content) VALUES ('s1', 'overflow')",
            [],
        )
        .unwrap_err();
    assert_eq!(
        failure.sqlite_error_code(),
        Some(rusqlite::ErrorCode::ConstraintViolation)
    );
    conn.assert_strings(CHUNK_ROWS, &[first, replacement]);
    assert_eq!(
        conn.scalar::<i64>("SELECT value FROM qa_chunk_generation", []),
        i64::MAX
    );
}

#[test]
fn deleting_one_chunk_vector_reads_only_the_row_with_that_rowid() {
    let (_dir, conn) = setup_test_db();

    let plan = conn.query_plan(DELETE_CHUNK_VECTOR, [1]);
    assert!(
        plan.iter()
            .any(|d| d.contains("vec_chunks VIRTUAL TABLE INDEX")),
        "{plan:?}"
    );
    assert!(!plan.iter().any(|d| d.contains("INDEX 0:")), "{plan:?}");
}

#[test]
fn removing_chunks_removes_the_vectors_with_their_ids_in_the_same_transaction() {
    let (_dir, mut conn) = setup_test_db();
    conn.seed_session("s1");
    conn.seed_session("s2");
    for (id, session) in [(1, "s1"), (2, "s1"), (3, "s2"), (4, "s2")] {
        conn.run(
            "INSERT INTO qa_chunks (id, session_id, content) VALUES (?1, ?2, ?3)",
            rusqlite::params![id, session, format!("chunk {id}")],
        );
        conn.seed_chunk_vector(id, &distinct_vector_of(id));
    }
    let all = embeddings(&conn);
    let rowids = |conn: &Connection| {
        embeddings(conn)
            .into_iter()
            .map(|(rowid, _)| rowid)
            .collect::<Vec<_>>()
    };
    for (removal, survivors) in [
        (ChunkRemoval::Session("s1"), [3, 4]),
        (
            ChunkRemoval::Unmatched {
                ids: "[1,3]",
                has_vectors: true,
            },
            [2, 4],
        ),
    ] {
        let tx = conn.transaction().unwrap();
        assert_eq!(removal.execute(&tx).unwrap(), 2);
        assert_eq!(rowids(&tx), survivors);
        let ids: Vec<i64> = tx.rows("SELECT id FROM qa_chunks ORDER BY id", [], |r| r.get(0));
        assert_eq!(ids, survivors);
        tx.rollback().unwrap();
        assert_eq!(embeddings(&conn), all);
    }
    let tx = conn.transaction().unwrap();
    ChunkRemoval::Session("s2").execute(&tx).unwrap();
    tx.commit().unwrap();
    assert_eq!(rowids(&conn), [1, 2]);
    let orphans: i64 = conn.scalar(&format!("SELECT count(*) {ORPHAN_EMBEDDINGS}"), []);
    assert_eq!(orphans, 0);
}

fn distinct_vector_of(id: i64) -> Vec<f32> {
    let mut vector = vec![0.0f32; EMBEDDING_DIMS];
    vector[0] = (id % 128) as f32 / INT8_SCALE;
    vector[1] = (id / 128 * 5) as f32 / INT8_SCALE;
    vector
}

#[test]
fn compacting_an_index_whose_middle_vector_block_was_removed_keeps_every_vector_on_its_chunk() {
    let (_dir, mut conn) = setup_test_db();
    let tx = conn.transaction().unwrap();
    for id in 1..=3072_i64 {
        tx.seed_chunk(id, &format!("chunk {id}"));
        tx.seed_chunk_vector(id, &distinct_vector_of(id));
    }
    tx.batch("DELETE FROM vec_chunks WHERE rowid BETWEEN 1025 AND 2048");
    tx.commit().unwrap();
    let block_rowids = "SELECT json_group_array(rowid) FROM vec_chunks_vector_chunks00";
    assert_eq!(
        conn.strings(block_rowids),
        ["[1,3]"],
        "the fixture must leave a gap in the vector block rowids"
    );
    let targets = [10, 2049, 3000];
    let nearest = || {
        targets.map(|id| {
        let bytes = quantize_int8(distinct_vector_of(id));
        conn.rows("SELECT rowid FROM vec_chunks WHERE embedding MATCH vec_int8(?1) AND k = 20 ORDER BY distance", [bytes], |r| r.get::<_, i64>(0))
    })
    };
    let before = nearest();

    assert_eq!(compact_and_checkpoint(&conn).unwrap(), 0);

    assert_eq!(conn.strings(block_rowids), ["[1,3]"]);
    conn.assert_count("vec_chunks_vector_chunks00 WHERE _rowid_ <> rowid", 0);
    let after = nearest();
    assert_eq!(after, before);
    assert_eq!(after.map(|ids| ids[0]), targets);
}
