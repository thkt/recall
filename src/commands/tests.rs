use crate::test_support::TestSql as _;
use std::{fs, sync::Arc};

use super::*;
use crate::test_support::{counts::MISSING_MODEL_NOTE, mock_loader};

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
    other_model.batch("CREATE TABLE embedding_identity (singleton INTEGER PRIMARY KEY, fingerprint TEXT, manifest TEXT);
             INSERT INTO embedding_identity VALUES (1, 'another model', '{}');");
    drop(other_model);

    open_or_create_db(&db_path).unwrap_err();

    let conn = Connection::open(&db_path).unwrap();
    let tables = conn.strings("SELECT name FROM sqlite_master ORDER BY name");
    let journal_mode: String = conn.scalar("PRAGMA journal_mode", []);
    assert_eq!(
        (tables, journal_mode),
        (vec!["embedding_identity".to_owned()], "delete".to_owned())
    );
}

#[test]
fn model_load_reports_reason_aware_notes_once() {
    for reason in [DegradedReason::NotInstalled, DegradedReason::ProbeFailed] {
        let expected = if reason == DegradedReason::NotInstalled {
            MISSING_MODEL_NOTE
        } else {
            "note: embedding model unavailable; results from text search only."
        };
        let mut notes = Vec::new();
        let result = report_model_load(Err(reason), |msg| notes.push(msg.to_owned()));
        assert_eq!(result.err(), Some(reason));
        assert_eq!(notes, [expected], "reason: {reason:?}");
    }
}

#[test]
fn successful_load_returns_the_same_embedder_without_a_note() {
    let loaded = mock_loader().unwrap();
    let returned = report_model_load(Ok(Arc::clone(&loaded)), |_| panic!("unexpected note"))
        .expect("a loaded embedder must be returned");
    assert!(
        Arc::ptr_eq(&returned, &loaded),
        "the returned embedder must be the one the loader opened"
    );
}

#[test]
fn an_index_whose_vectors_are_not_512_wide_is_never_bound_or_written_even_without_an_identity() {
    for (table, accepted) in [
        ("INT8[512]", true),
        ("INT8[768]", false),
        ("FLOAT[768]", false),
        ("FLOAT[5120]", false),
    ] {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("recall.db");
        db::open_db(&path).unwrap().batch(&format!(
            "DROP TABLE vec_chunks; CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding {table});"
        ));
        let original = fs::read(&path).unwrap();
        let opened = open_or_create_db(&path);
        assert_eq!(opened.is_ok(), accepted, "{table}");
        let (reader, _) = db::open_db_readonly(&path).unwrap();
        assert_eq!(
            model::check_selected_index(&reader).is_ok(),
            accepted,
            "{table}"
        );
        if !accepted {
            assert!(
                opened
                    .unwrap_err()
                    .to_string()
                    .contains("identity mismatch"),
                "{table}"
            );
            assert!(fs::read(&path).unwrap() == original, "{table}");
        }
    }
}
