use std::fs;

use super::*;
use crate::test_support::TestSql as _;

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
fn writing_an_index_from_tokenizers_1_0_0_fails_before_changing_its_schema_or_journal_mode() {
    let dir = tempfile::TempDir::new().unwrap();
    let db_path = dir.path().join("recall.db");
    let other_model = Connection::open(&db_path).unwrap();
    other_model.batch("CREATE TABLE embedding_identity (singleton INTEGER PRIMARY KEY, fingerprint TEXT, manifest TEXT);
             INSERT INTO embedding_identity VALUES (1, 'bc31447bc2329503f7f52f511083234985e5f7c06fa61f8cb384298d9624b0ed', '{}');");
    drop(other_model);

    let error = open_or_create_db(&db_path).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<RecallError>(),
        Some(RecallError::DataError(message)) if message.contains("identity mismatch")
    ));

    let conn = Connection::open(&db_path).unwrap();
    let tables = conn.strings("SELECT name FROM sqlite_master ORDER BY name");
    let journal_mode: String = conn.scalar("PRAGMA journal_mode", []);
    assert_eq!(
        (tables, journal_mode),
        (vec!["embedding_identity".to_owned()], "delete".to_owned())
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
