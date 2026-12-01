use super::{cache::cache_bases, digest_hex};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
};

pub(super) fn record_key<'a>(fields: impl IntoIterator<Item = &'a [u8]>) -> String {
    let mut hash = Sha256::new();
    for bytes in fields {
        hash.update(bytes.len().to_le_bytes());
        hash.update(bytes);
    }
    digest_hex(&hash.finalize())
}

pub(super) fn host_state_dir(leaf: &str) -> Option<PathBuf> {
    let base = cache_bases(env::var_os("HOME")).next()?;
    Some(base.join("recall").join(leaf))
}

pub(super) fn next_nonce() -> u64 {
    static NONCE: AtomicU64 = AtomicU64::new(0);
    NONCE.fetch_add(1, Ordering::Relaxed)
}

pub(super) fn owner_only_new_file() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
}

pub(super) fn write_atomically(target: &Path, contents: &str) -> io::Result<()> {
    target.parent().map_or(Ok(()), fs::create_dir_all)?;
    let temp = target.with_file_name(format!(".{}.{}.tmp", process::id(), next_nonce()));
    let mut file = owner_only_new_file().open(&temp)?;
    let result = file
        .write_all(contents.as_bytes())
        .and_then(|()| fs::rename(&temp, target));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}
