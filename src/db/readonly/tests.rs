use super::*;
use crate::db::{collect_strings, open_db, seed_session};

#[path = "../../../tests/support/stale_snapshot_note.rs"]
mod stale_snapshot_note;
use stale_snapshot_note::READ_ONLY_DIR_NOTE;

const WRITABLE_DIR_NOTE: &str = "read-only open cannot see uncheckpointed changes in the \
     write-ahead log; run `recall index` to checkpoint them.";

fn file_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

#[test]
fn only_an_immutable_read_with_nonempty_wal_needs_a_checkpoint_note() {
    let dir = tempfile::TempDir::new().unwrap();
    let db = dir.path().join("recall.db");
    let wal = wal_path(&db);
    for (contents, expected) in [
        (None, None),
        (Some(""), None),
        (Some("uncommitted"), Some(WRITABLE_DIR_NOTE)),
    ] {
        if let Some(contents) = contents {
            fs::write(&wal, contents).unwrap();
        }
        assert_eq!(OpenTier::Direct.stale_wal_note(&db), None);
        assert_eq!(OpenTier::Immutable.stale_wal_note(&db).as_deref(), expected);
    }
    assert_eq!(file_names(dir.path()), ["recall.db-wal"]);
    let leftover = write_probe_path(dir.path());
    fs::write(&leftover, b"stale").unwrap();
    assert_eq!(
        OpenTier::Immutable.stale_wal_note(&db).as_deref(),
        Some(WRITABLE_DIR_NOTE)
    );
    assert_eq!(fs::read_to_string(leftover).unwrap(), "stale");
}

#[cfg(unix)]
#[test]
fn an_unwritable_directory_requires_copying_the_wal_with_the_database() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::TempDir::new().unwrap();
    let db = dir.path().join("recall.db");
    fs::write(wal_path(&db), b"uncommitted").unwrap();
    // 0575 has a group write bit, but the owner cannot create a file.
    for mode in [0o555, 0o575] {
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(mode)).unwrap();
        if root_skip::skip_if_root(dir.path()) {
            return;
        }
        let note = OpenTier::Immutable.stale_wal_note(&db);
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(note.as_deref(), Some(READ_ONLY_DIR_NOTE));
    }
}

#[test]
fn a_read_only_open_in_a_writable_directory_opens_the_live_database_and_rejects_writes() {
    let dir = tempfile::TempDir::new().unwrap();
    let db = dir.path().join("recall.db");
    let uncheckpointed_writer = open_db(&db).unwrap();
    seed_session(&uncheckpointed_writer, "s1");

    let (conn, tier) = open_db_readonly(&db).unwrap();
    let error = conn
        .execute("CREATE TABLE probe_write (x INTEGER)", [])
        .unwrap_err();

    assert_eq!(
        (
            tier,
            collect_strings(&conn, "SELECT session_id FROM sessions"),
            error.to_string()
        ),
        (
            OpenTier::Direct,
            vec!["s1".to_owned()],
            "attempt to write a readonly database".to_owned()
        )
    );
}

#[test]
fn a_read_only_open_of_a_missing_database_fails_without_creating_any_file() {
    let dir = tempfile::TempDir::new().unwrap();
    let missing = dir.path().join("nope.db");

    let error = open_db_readonly(&missing).err().unwrap();

    assert_eq!(
        (error.to_string(), file_names(dir.path())),
        (
            format!("unable to open database file: {}", missing.display()),
            Vec::<String>::new()
        )
    );
}

#[cfg(unix)]
#[test]
fn a_read_only_open_of_a_missing_database_in_a_read_only_directory_fails_with_the_path_it_was_given()
 {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::TempDir::new().unwrap();
    let missing = dir.path().join("nope.db");
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o555)).unwrap();

    if root_skip::skip_if_root(dir.path()) {
        return;
    }

    let result = open_db_readonly(&missing);
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).unwrap();

    assert_eq!(
        result.err().unwrap().to_string(),
        format!("unable to open database file: {}", missing.display())
    );
}

#[cfg(unix)]
#[test]
fn a_database_in_a_read_only_directory_whose_name_holds_uri_delimiters_opens_from_its_last_checkpoint()
 {
    use std::os::unix::fs::PermissionsExt;

    let root = tempfile::TempDir::new().unwrap();
    let uri_delimiters_and_a_multibyte_character = "a%20b#c?d日";
    let dir = root.path().join(uri_delimiters_and_a_multibyte_character);
    fs::create_dir(&dir).unwrap();
    let db = dir.join("recall.db");
    seed_session(&open_db(&db).unwrap(), "s1");
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();

    if root_skip::skip_if_root(&dir) {
        return;
    }

    let opened = open_db_readonly(&db);
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();

    let (conn, tier) = opened.unwrap();
    assert_eq!(
        (
            tier,
            collect_strings(&conn, "SELECT session_id FROM sessions")
        ),
        (OpenTier::Immutable, vec!["s1".to_owned()])
    );
}

#[cfg(unix)]
#[test]
fn failing_to_remove_the_write_probe_warns_with_its_path_and_the_error() {
    use std::sync::Mutex;
    use tracing::subscriber::with_default;

    let dir = tempfile::TempDir::new().unwrap();
    let log = dir.path().join("log");
    let subscriber = tracing_subscriber::fmt()
        .with_env_filter(crate::LOG_FILTER_DEFAULT)
        .with_writer(Mutex::new(fs::File::create(&log).unwrap()))
        .with_ansi(false)
        .without_time()
        .finish();

    with_default(subscriber, || {
        remove_write_probe(Path::new("/nonexistent-recall-dir/.recall-write-probe-0"));
    });

    assert_eq!(
        fs::read_to_string(&log).unwrap(),
        " WARN recall::db: failed to remove write probe \
         probe=/nonexistent-recall-dir/.recall-write-probe-0 \
         error=No such file or directory (os error 2)\n"
    );
}

#[cfg(target_os = "macos")]
fn shm_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push("-shm");
    PathBuf::from(s)
}

#[cfg(target_os = "macos")]
struct ReadOnlyMount {
    mountpoint: tempfile::TempDir,
    _dmg_dir: tempfile::TempDir,
}

#[cfg(target_os = "macos")]
impl Drop for ReadOnlyMount {
    fn drop(&mut self) {
        use std::process::Command;

        match Command::new("hdiutil")
            .args(["detach", "-force", "-quiet"])
            .arg(self.mountpoint.path())
            .status()
        {
            Ok(status) if status.success() => {}
            result => eprintln!(
                "hdiutil detach {} failed ({result:?}); the recalltest volume may stay mounted",
                self.mountpoint.path().display()
            ),
        }
    }
}

#[cfg(target_os = "macos")]
impl ReadOnlyMount {
    fn db_path(&self) -> PathBuf {
        self.mountpoint.path().join("recall.db")
    }
}

#[cfg(target_os = "macos")]
fn attach_readonly_wal_only_db() -> ReadOnlyMount {
    use std::process::Command;

    let stage = tempfile::TempDir::new().unwrap();
    let src_dir = stage.path().join("src");
    fs::create_dir(&src_dir).unwrap();
    let db_path = src_dir.join("recall.db");
    {
        let conn = open_db(&db_path).unwrap();
        drop(conn);
    }
    fs::remove_file(shm_path(&db_path)).ok();
    fs::write(wal_path(&db_path), b"synthetic-uncommitted-wal-bytes").unwrap();

    let dmg_path = stage.path().join("recall.dmg");
    let create = Command::new("hdiutil")
        .args(["create", "-volname", "recalltest", "-srcfolder"])
        .arg(&src_dir)
        .args(["-fs", "HFS+", "-format", "UDZO", "-ov"])
        .arg(&dmg_path)
        .output()
        .expect("failed to spawn hdiutil create");
    assert!(
        create.status.success(),
        "hdiutil create failed: {}",
        String::from_utf8_lossy(&create.stderr)
    );

    let mountpoint = tempfile::TempDir::new().unwrap();
    let attach = Command::new("hdiutil")
        .args(["attach", "-readonly", "-nobrowse", "-mountpoint"])
        .arg(mountpoint.path())
        .arg(&dmg_path)
        .output()
        .expect("failed to spawn hdiutil attach");
    assert!(
        attach.status.success(),
        "hdiutil attach failed: {}",
        String::from_utf8_lossy(&attach.stderr)
    );

    ReadOnlyMount {
        mountpoint,
        _dmg_dir: stage,
    }
}

#[cfg(target_os = "macos")]
#[test]
fn a_read_only_mount_without_shared_memory_opens_the_checkpoint_and_requires_a_copy() {
    let mount = attach_readonly_wal_only_db();

    let (conn, tier) = open_db_readonly(&mount.db_path())
        .expect("open_db_readonly must succeed via the immutable fallback");
    assert_eq!(
        tier,
        OpenTier::Immutable,
        "a read-only mount without -shm must select the immutable tier"
    );

    conn.query_row("SELECT count(*) FROM sqlite_master", [], |_| Ok(()))
        .expect("sqlite_master read must succeed (no SQLITE_CANTOPEN error 14)");
    assert_eq!(
        tier.stale_wal_note(&mount.db_path()).as_deref(),
        Some(READ_ONLY_DIR_NOTE)
    );
}

#[test]
fn a_read_only_open_under_a_missing_directory_fails_without_creating_the_directory() {
    let dir = tempfile::TempDir::new().unwrap();
    let db = dir.path().join("nonexistent_subdir").join("recall.db");

    let error = open_db_readonly(&db).err().unwrap();

    assert_eq!(
        (error.to_string(), file_names(dir.path())),
        (
            format!("unable to open database file: {}", db.display()),
            Vec::<String>::new()
        )
    );
}

#[test]
fn a_path_without_a_parent_component_stays_classified_writable() {
    assert!(
        !dir_is_unwritable(Path::new("/")),
        "the filesystem root (no parent) must not be classified unwritable"
    );
}

#[cfg(unix)]
#[path = "../../../tests/support/root_skip.rs"]
mod root_skip;

#[cfg(unix)]
#[test]
fn root_check_treats_a_directory_it_can_write_as_root_and_sets_its_mode_to_0o755() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::TempDir::new().unwrap();

    let got = root_skip::skip_if_root(dir.path());

    assert!(
        got,
        "create succeeding (root, or here a still-writable dir) must report true"
    );
    assert_eq!(
        fs::read_dir(dir.path()).unwrap().count(),
        0,
        "no entry (probe or otherwise) may remain directly under dir"
    );
    let mode = fs::metadata(dir.path()).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o755, "dir's write bits must be restored to 0o755");
}

#[cfg(unix)]
#[test]
fn the_unit_suite_fails_when_run_as_root() {
    root_skip::assert_root_canary();
}

#[cfg(unix)]
#[test]
fn db_tests_leave_the_root_probe_file_name_to_the_shared_root_check() {
    root_skip::assert_probe_literal_not_inlined(
        include_str!("tests.rs"),
        "src/db/readonly/tests.rs",
    );
    root_skip::assert_probe_literal_not_inlined(include_str!("../tests.rs"), "src/db/tests.rs");
}
