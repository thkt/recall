use super::*;
use crate::db::open_db;
use crate::test_support::{TestSql as _, capture_warnings};

#[path = "../../../tests/support/index_directory.rs"]
mod index_directory;
use index_directory::{READ_ONLY_DIR_NOTE, listing};

const WRITABLE_DIR_NOTE: &str = "read-only open cannot see uncheckpointed changes in the \
     write-ahead log; run `recall index` to checkpoint them.";

#[test]
fn only_an_immutable_read_with_nonempty_wal_needs_a_checkpoint_note() {
    let dir = tempfile::TempDir::new().unwrap();
    let db = dir.path().join("recall.db");
    let wal = wal_path(&db);
    for contents in [None, Some(""), Some("uncommitted")] {
        if let Some(contents) = contents {
            fs::write(&wal, contents).unwrap();
        }
        for (mode, remedy) in [
            (0o755, WRITABLE_DIR_NOTE),
            (0o555, READ_ONLY_DIR_NOTE),
            (0o575, READ_ONLY_DIR_NOTE),
        ] {
            let _restore = permissions::temporary_mode(dir.path(), mode);
            let expected = contents
                .is_some_and(|body| !body.is_empty())
                .then_some(remedy);
            assert_eq!(OpenTier::Direct.stale_wal_note(&db), None);
            assert_eq!(
                OpenTier::Immutable.stale_wal_note(&db).as_deref(),
                expected,
                "{mode:o} {contents:?}"
            );
        }
    }
    assert_eq!(listing(dir.path()), ["recall.db-wal"]);
    let leftover = dir
        .path()
        .join(format!(".recall-write-probe-{}", process::id()));
    fs::write(&leftover, b"stale").unwrap();
    assert_eq!(
        OpenTier::Immutable.stale_wal_note(&db).as_deref(),
        Some(WRITABLE_DIR_NOTE)
    );
    assert_eq!(fs::read_to_string(leftover).unwrap(), "stale");
}

fn assert_read_only_sessions(db: &Path, expected_tier: OpenTier, ids: &[&str]) {
    let (conn, tier) = open_db_readonly(db).unwrap();
    assert_eq!(tier, expected_tier);
    conn.assert_strings("SELECT session_id FROM sessions ORDER BY session_id", ids);
    assert_eq!(conn.scalar::<i64>("PRAGMA busy_timeout", []), 30_000);
    assert_eq!(
        conn.execute("CREATE TABLE probe_write (x INTEGER)", [])
            .unwrap_err()
            .to_string(),
        "attempt to write a readonly database"
    );
}

fn assert_missing_db(parent: &Path, missing: &Path) {
    let before = listing(parent);
    assert_eq!(
        open_db_readonly(missing).unwrap_err().to_string(),
        format!("unable to open database file: {}", missing.display())
    );
    assert_eq!(listing(parent), before);
}

#[test]
fn read_only_opens_follow_the_live_wal_or_checkpoint_in_the_named_directory() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("a%20b#c?d日");
    fs::create_dir(&dir).unwrap();
    let db = dir.join("recall.db");
    for path in ["absent.db", "absent/recall.db"] {
        assert_missing_db(&dir, &dir.join(path));
    }
    let writer = open_db(&db).unwrap();
    writer.seed_session("s1");
    assert!(fs::metadata(wal_path(&db)).unwrap().len() > 0);
    assert_read_only_sessions(&db, OpenTier::Direct, &["s1"]);
    drop(writer);
    let before = fs::read(&db).unwrap();
    let alias = root.path().join("a b#c?d日");
    fs::create_dir(&alias).unwrap();
    open_db(&alias.join("recall.db"))
        .unwrap()
        .seed_session("wrong-db");
    let corrupt = dir.join("corrupt.db");
    fs::write(&corrupt, [b'x'; 100]).unwrap();
    let _restore = permissions::temporary_mode(&dir, 0o555);
    assert_missing_db(&dir, &dir.join("absent.db"));
    assert_eq!(
        open_db_readonly(&corrupt).unwrap_err().to_string(),
        "file is not a database"
    );
    assert_read_only_sessions(&db, OpenTier::Immutable, &["s1"]);
    let doubled_root = PathBuf::from(format!("/{}", db.display()));
    assert_read_only_sessions(&doubled_root, OpenTier::Immutable, &["s1"]);
    assert!(fs::read(&db).unwrap() == before);
}

#[test]
fn failing_to_remove_the_write_probe_warns_with_its_path_and_the_error() {
    let ((), warnings) = capture_warnings(|| {
        remove_write_probe(Path::new("/nonexistent-recall-dir/.recall-write-probe-0"));
    });
    assert_eq!(
        warnings,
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
    let live = stage.path().join("live.db");
    let writer = open_db(&live).unwrap();
    writer.seed_session("s1");
    writer.batch("PRAGMA wal_checkpoint(TRUNCATE); PRAGMA wal_autocheckpoint=0;");
    writer.seed_session("s2");
    assert_read_only_sessions(&live, OpenTier::Direct, &["s1", "s2"]);
    fs::copy(&live, &db).unwrap();
    assert!(fs::copy(wal_path(&live), wal_path(&db)).unwrap() > 0);
    drop(writer);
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
    assert_read_only_sessions(&db, OpenTier::Immutable, &["s1"]);
    assert_eq!(
        OpenTier::Immutable.stale_wal_note(&db).as_deref(),
        Some(READ_ONLY_DIR_NOTE)
    );
    let copy = stage.path().join("recovered.db");
    fs::copy(&db, &copy).unwrap();
    fs::copy(wal_path(&db), wal_path(&copy)).unwrap();
    assert_read_only_sessions(&copy, OpenTier::Direct, &["s1", "s2"]);
}

#[test]
fn a_path_without_a_parent_component_stays_classified_writable() {
    assert!(
        !dir_is_unwritable(Path::new("/")),
        "the filesystem root (no parent) must not be classified unwritable"
    );
}

use crate::test_support::permissions;
