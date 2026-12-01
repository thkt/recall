use std::fs;

use super::search::run_search_with;
use super::show::{DEFAULT_WINDOW, run_show};
use super::status::run_status_with;
use super::*;
use crate::embedder;
use crate::test_support::{mock_loader, search_command, vec_chunk_count};

#[cfg(unix)]
#[test]
fn new_indexes_are_owner_only_and_reopening_keeps_their_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::TempDir::new().unwrap();
    let db_path = dir.path().join("recall").join("recall.db");

    open_or_create_db(&db_path).unwrap();

    let mode = || fs::metadata(&db_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(), 0o600);
    fs::set_permissions(&db_path, fs::Permissions::from_mode(0o640)).unwrap();
    open_or_create_db(&db_path).unwrap();
    assert_eq!(mode(), 0o640);
}

#[test]
fn opening_an_index_whose_parent_directory_cannot_be_created_fails_naming_the_database_file() {
    let dir = tempfile::TempDir::new().unwrap();
    let blocker = dir.path().join("not_a_dir");
    fs::write(&blocker, b"existing").unwrap();

    let err = open_or_create_db(&blocker.join("sub").join("recall.db")).unwrap_err();

    assert_eq!(err.to_string(), "Failed to create database file");
}

#[test]
fn opening_an_index_for_another_model_for_writing_fails_before_changing_its_schema_or_journal_mode()
{
    let dir = tempfile::TempDir::new().unwrap();
    let db_path = dir.path().join("recall.db");
    let other_model = Connection::open(&db_path).unwrap();
    other_model
        .execute_batch(
            "CREATE TABLE embedding_identity (singleton INTEGER PRIMARY KEY, fingerprint TEXT, manifest TEXT);
             INSERT INTO embedding_identity VALUES (1, 'another model', '{}');",
        )
        .unwrap();
    drop(other_model);

    open_or_create_db(&db_path).unwrap_err();

    let conn = Connection::open(&db_path).unwrap();
    let tables = db::collect_strings(&conn, "SELECT name FROM sqlite_master ORDER BY name");
    let journal_mode: String = conn
        .query_row("PRAGMA journal_mode", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        (tables, journal_mode),
        (vec!["embedding_identity".to_owned()], "delete".to_owned())
    );
}

#[test]
fn try_load_embedder_cached_reports_reason_aware_notes_once() {
    for (reason, expected) in [
        (
            DegradedReason::NotInstalled,
            vec![
                "note: embedding model not installed; run `recall model download` to enable semantic search.",
            ],
        ),
        (
            DegradedReason::ProbeFailed,
            vec!["note: embedding model unavailable; results from text search only."],
        ),
        (
            DegradedReason::BackendUnavailable,
            vec!["note: embedding model unavailable; results from text search only."],
        ),
        (DegradedReason::Disabled, vec![]),
    ] {
        let mut notes = Vec::new();
        let result = try_load_embedder_cached_with_reporter(
            || Err(reason),
            |msg| notes.push(msg.to_owned()),
        );

        assert_eq!(result.err(), Some(reason));
        assert_eq!(notes, expected, "reason: {reason:?}");
    }
}

#[test]
fn try_load_embedder_cached_returns_loaded_embedder() {
    let loaded: Arc<dyn Embed> = Arc::new(embedder::MockEmbedder::new());
    let returned = try_load_embedder_cached_with(|| Ok(Arc::clone(&loaded)))
        .expect("a loaded embedder must be returned");
    assert!(
        Arc::ptr_eq(&returned, &loaded),
        "the returned embedder must be the one the loader opened"
    );
}

#[test]
fn read_commands_use_a_v0_14_index_without_migrating_it() {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("recall.db");
    let conn = db::open_v0_14_index(&path);
    db::seed_session(&conn, "s1");
    let content = "synthetic legacy content";
    db::seed_chunk(&conn, 1, content);
    conn.execute(
        "INSERT INTO messages (session_id, role, text) VALUES ('s1', 'user', ?1)",
        [content],
    )
    .unwrap();
    let vector = embedder::MockEmbedder::deterministic_vector(content);
    conn.execute(
        "INSERT INTO vec_chunks (embedding, chunk_id, sub_idx) VALUES (?1, 1, 0)",
        [embedder::f32_as_bytes(&vector)],
    )
    .unwrap();
    drop(conn);
    let db_path = Some(path.clone());
    for bound in [false, true] {
        if bound {
            let mut writer = Connection::open(&path).unwrap();
            writer.execute_batch("PRAGMA journal_mode=WAL").unwrap();
            model::bind_index(&mut writer, model::selected()).unwrap();
        }
        let original = fs::read(&path).unwrap();
        let status = run_status_with(false, &db_path, || true).unwrap();
        assert_eq!(status.data["sessions"], 1);
        assert_eq!(status.data["qa_chunks"], 1);
        assert_eq!(status.data["embedded"], 1);
        let show = run_show("s1", false, None, DEFAULT_WINDOW, &db_path).unwrap();
        assert!(show.markdown.contains(content));
        let search = run_search_with(search_command(content), &db_path, mock_loader).unwrap();
        assert!(!search.degraded);
        let results = search.data["results"].as_array().unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["session_id"], "s1");
        assert!(search.markdown.contains(content));

        let (conn, _) = db::open_db_readonly(&path).unwrap();
        assert!(
            fs::read(&path).unwrap() == original,
            "reads must leave the entire file intact"
        );
        assert_eq!(vec_chunk_count(&conn), 1);
        let saved: Vec<u8> = conn
            .query_row("SELECT embedding FROM vec_chunks", [], |r| r.get(0))
            .unwrap();
        assert_eq!(saved, embedder::f32_as_bytes(&vector));
    }
}
