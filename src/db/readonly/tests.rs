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

fn assert_read_only_session(db: &Path, expected_tier: OpenTier) {
    let (conn, tier) = open_db_readonly(db).unwrap();
    assert_eq!(tier, expected_tier);
    assert_eq!(
        collect_strings(&conn, "SELECT session_id FROM sessions"),
        ["s1"]
    );
    assert_eq!(
        conn.query_row("PRAGMA busy_timeout", [], |row| row.get::<_, i64>(0))
            .unwrap(),
        30_000
    );
    assert_eq!(
        conn.execute("CREATE TABLE probe_write (x INTEGER)", [])
            .unwrap_err()
            .to_string(),
        "attempt to write a readonly database"
    );
}

#[test]
fn a_read_only_open_in_a_writable_directory_reads_the_live_wal() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("recall.db");
    let writer = open_db(&db).unwrap();
    seed_session(&writer, "s1");
    assert_read_only_session(&db, OpenTier::Direct);
}

fn assert_missing_db(parent: &Path, missing: &Path) {
    let before = file_names(parent);
    assert_eq!(
        open_db_readonly(missing).unwrap_err().to_string(),
        format!("unable to open database file: {}", missing.display())
    );
    assert_eq!(file_names(parent), before);
}

#[test]
fn a_missing_database_or_parent_fails_without_creating_files() {
    let dir = tempfile::tempdir().unwrap();
    for path in ["absent.db", "absent/recall.db"] {
        assert_missing_db(dir.path(), &dir.path().join(path));
    }
}

#[cfg(unix)]
#[test]
fn an_unwritable_directory_with_uri_delimiters_reads_its_checkpoint_or_reports_the_missing_path() {
    use std::{mem::DropGuard, os::unix::fs::PermissionsExt};

    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("a%20b#c?d日");
    fs::create_dir(&dir).unwrap();
    let db = dir.join("recall.db");
    seed_session(&open_db(&db).unwrap(), "s1");
    let before = fs::read(&db).unwrap();
    let alias = root.path().join("a b#c?d日");
    fs::create_dir(&alias).unwrap();
    seed_session(&open_db(&alias.join("recall.db")).unwrap(), "wrong-db");
    let corrupt = dir.join("corrupt.db");
    fs::write(&corrupt, [b'x'; 100]).unwrap();
    let permissions = fs::metadata(&dir).unwrap().permissions();
    let _restore = DropGuard::new(&dir, |dir| fs::set_permissions(dir, permissions).unwrap());
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
    if !root_skip::skip_if_root(&dir) {
        assert_missing_db(&dir, &dir.join("absent.db"));
        assert_eq!(
            open_db_readonly(&corrupt).unwrap_err().to_string(),
            "file is not a database"
        );
        assert_read_only_session(&db, OpenTier::Immutable);
        assert!(fs::read(&db).unwrap() == before);
    }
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
#[test]
fn a_read_only_mount_without_shared_memory_opens_the_checkpoint_and_requires_a_copy() {
    use std::{mem::DropGuard, process::Command};

    let stage = tempfile::tempdir().unwrap();
    let src = stage.path().join("src");
    fs::create_dir(&src).unwrap();
    let db = src.join("recall.db");
    seed_session(&open_db(&db).unwrap(), "s1");
    let _ = fs::remove_file(src.join("recall.db-shm"));
    fs::write(wal_path(&db), b"synthetic-uncommitted-wal-bytes").unwrap();
    let dmg = stage.path().join("recall.dmg");
    let run = |cmd: &mut Command| {
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "{cmd:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run(Command::new("hdiutil")
        .args(["create", "-volname", "recalltest", "-srcfolder"])
        .arg(&src)
        .args(["-fs", "HFS+", "-format", "UDZO", "-ov"])
        .arg(&dmg));
    let mount = tempfile::tempdir().unwrap();
    run(Command::new("hdiutil")
        .args(["attach", "-readonly", "-nobrowse", "-mountpoint"])
        .arg(mount.path())
        .arg(&dmg));
    let _mounted = DropGuard::new(mount.path(), |path| {
        match Command::new("hdiutil")
            .args(["detach", "-force", "-quiet"])
            .arg(path)
            .status()
        {
            Ok(status) if status.success() => {}
            result => eprintln!(
                "hdiutil detach {} failed ({result:?}); the recalltest volume may stay mounted",
                path.display()
            ),
        }
    });

    let db = mount.path().join("recall.db");
    assert_read_only_session(&db, OpenTier::Immutable);
    assert_eq!(
        OpenTier::Immutable.stale_wal_note(&db).as_deref(),
        Some(READ_ONLY_DIR_NOTE)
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
