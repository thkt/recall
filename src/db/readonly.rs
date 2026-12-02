use super::ensure_sqlite_vec;
use anyhow::Result;
use rusqlite::{Connection, OpenFlags};
use std::{
    fmt::Write as _,
    fs, io,
    path::{Path, PathBuf},
    process,
    time::Duration,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenTier {
    Direct,
    Immutable,
}

pub fn open_db_readonly(path: &Path) -> Result<(Connection, OpenTier)> {
    ensure_sqlite_vec()?;
    let open = |path: &Path| -> rusqlite::Result<Connection> {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI;
        let conn = Connection::open_with_flags(path, flags)?;
        conn.busy_timeout(Duration::from_secs(30))?;
        Ok(conn)
    };
    let conn = open(path)?;
    match conn.query_row("SELECT count(*) FROM sqlite_master", [], |_| Ok(())) {
        Ok(()) => Ok((conn, OpenTier::Direct)),
        Err(e)
            if matches!(
                e.sqlite_error_code(),
                Some(rusqlite::ErrorCode::CannotOpen | rusqlite::ErrorCode::ReadOnly)
            ) && dir_is_unwritable(path) =>
        {
            drop(conn);
            Ok((open(Path::new(&immutable_uri(path)))?, OpenTier::Immutable))
        }
        Err(e) => Err(e.into()),
    }
}

fn dir_is_unwritable(db_path: &Path) -> bool {
    let dir = match db_path.parent() {
        Some(dir) if dir.as_os_str().is_empty() => Path::new("."),
        Some(dir) => dir,
        None => return false,
    };
    let Ok(meta) = fs::metadata(dir) else {
        return false;
    };
    meta.permissions().readonly() || dir_write_probe_fails(dir)
}

fn dir_write_probe_fails(dir: &Path) -> bool {
    let probe = write_probe_path(dir);
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            remove_write_probe(&probe);
            false
        }
        Err(e) => matches!(
            e.kind(),
            io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem
        ),
    }
}

fn write_probe_path(dir: &Path) -> PathBuf {
    dir.join(format!(".recall-write-probe-{}", process::id()))
}

fn remove_write_probe(probe: &Path) {
    if let Err(e) = fs::remove_file(probe) {
        tracing::warn!(target: "recall::db", probe = %probe.display(), error = %e, "failed to remove write probe");
    }
}

fn immutable_uri(path: &Path) -> String {
    let bytes = path.as_os_str().as_encoded_bytes();
    let mut out = String::with_capacity(bytes.len() + "file:?immutable=1".len());
    out.push_str("file:");
    for &b in bytes {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => {
                out.push(b as char);
            }
            _ => write!(out, "%{b:02X}").expect("writing into a String cannot fail"),
        }
    }
    out.push_str("?immutable=1");
    out
}

fn wal_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push("-wal");
    PathBuf::from(s)
}

impl OpenTier {
    pub(crate) fn stale_wal_note(self, path: &Path) -> Option<String> {
        if self != Self::Immutable || fs::metadata(wal_path(path)).ok()?.len() == 0 {
            return None;
        }
        let remedy = if dir_is_unwritable(path) {
            "the directory is read-only, so copy the DB together with its \
             `-wal` (and `-shm`, if present) sidecar files elsewhere and run \
             `recall index --db-path <copy>` to checkpoint them there."
        } else {
            "run `recall index` to checkpoint them."
        };
        Some(format!(
            "read-only open cannot see uncheckpointed changes in the write-ahead log; {remedy}"
        ))
    }
}

#[cfg(test)]
mod tests;
