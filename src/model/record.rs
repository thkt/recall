use super::{cache::cache_bases, digest::digest_hex};
use crate::runtime::create_private_file;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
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

pub(super) fn allow_missing<T>(result: io::Result<T>) -> io::Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) fn warn_unless_missing<T>(
    result: io::Result<T>,
    warn: impl FnOnce(&io::Error),
) -> Option<T> {
    allow_missing(result).inspect_err(warn).ok().flatten()
}

pub(super) fn write_atomically(target: &Path, contents: &str) -> io::Result<()> {
    target.parent().map_or(Ok(()), fs::create_dir_all)?;
    let temp = target.with_file_name(format!(".{}.{}.tmp", process::id(), next_nonce()));
    publish_private_file(&temp, target, |f| f.write_all(contents.as_bytes())).map(drop)
}

pub(super) fn publish_private_file<E: From<io::Error>>(
    temp: &Path,
    target: &Path,
    prepare: impl FnOnce(&mut fs::File) -> Result<(), E>,
) -> Result<fs::File, E> {
    let mut file = create_private_file(temp)?;
    publish_staged(temp, target, prepare(&mut file))?;
    Ok(file)
}

pub(super) fn publish_staged<E: From<io::Error>>(
    temp: &Path,
    target: &Path,
    prepared: Result<(), E>,
) -> Result<(), E> {
    prepared
        .and_then(|()| fs::rename(temp, target).map_err(E::from))
        .inspect_err(|_| {
            let _ = fs::remove_file(temp);
        })
}
