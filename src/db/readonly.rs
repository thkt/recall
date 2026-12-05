use super::open_connection;
use anyhow::Result;
use rusqlite::{Connection, OpenFlags};
use std::{
    fs, io,
    path::{Path, PathBuf},
    process,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenTier {
    Direct,
    Immutable,
}

pub fn open_db_readonly(path: &Path) -> Result<(Connection, OpenTier)> {
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI;
    let conn = open_connection(path, flags)?;
    match conn.query_row("SELECT count(*) FROM sqlite_master", [], |_| Ok(())) {
        Ok(()) => Ok((conn, OpenTier::Direct)),
        Err(e)
            if matches!(
                e.sqlite_error_code(),
                Some(rusqlite::ErrorCode::CannotOpen | rusqlite::ErrorCode::ReadOnly)
            ) && dir_is_unwritable(path) =>
        {
            drop(conn);
            Ok((
                open_connection(Path::new(&immutable_uri(path)), flags)?,
                OpenTier::Immutable,
            ))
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
    if meta.permissions().readonly() {
        return true;
    }
    let probe = dir.join(format!(".recall-write-probe-{}", process::id()));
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

fn remove_write_probe(probe: &Path) {
    if let Err(e) = fs::remove_file(probe) {
        tracing::warn!(target: "recall::db", probe = %probe.display(), error = %e, "failed to remove write probe");
    }
}

fn immutable_uri(path: &Path) -> String {
    use percent_encoding::{NON_ALPHANUMERIC, percent_encode};
    const PATH: &percent_encoding::AsciiSet = &NON_ALPHANUMERIC
        .remove(b'-')
        .remove(b'.')
        .remove(b'_')
        .remove(b'~')
        .remove(b'/');
    let encoded = percent_encode(path.as_os_str().as_encoded_bytes(), PATH);
    let empty_authority = if path.is_absolute() { "//" } else { "" };
    format!("file:{empty_authority}{encoded}?immutable=1")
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
