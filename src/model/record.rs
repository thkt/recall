use super::digest_hex;
use sha2::{Digest, Sha256};
use std::{
    env,
    ffi::OsStr,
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
    state_dir(
        env::var_os("HF_HOME").as_deref(),
        env::var_os("XDG_CACHE_HOME").as_deref(),
        env::var_os("HOME").as_deref(),
        leaf,
    )
}

fn state_dir(
    hf_home: Option<&OsStr>,
    xdg_cache_home: Option<&OsStr>,
    home: Option<&OsStr>,
    leaf: &str,
) -> Option<PathBuf> {
    let base = hf_home
        .map(PathBuf::from)
        .or_else(|| {
            xdg_cache_home
                .map(PathBuf::from)
                .filter(|path| path.is_absolute())
        })
        .or_else(|| home.map(|home| Path::new(home).join(".cache")))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probe_record_directory_follows_xdg_cache_home_and_stays_outside_embedding_models() {
        let home = OsStr::new("/home/u");
        let xdg = OsStr::new("/xdg/cache");

        let dir = state_dir(None, Some(xdg), Some(home), "probe").unwrap();

        assert_eq!(dir, Path::new("/xdg/cache/recall/probe"));
        assert!(!dir.starts_with("/xdg/cache/embedding-models"));
        assert_eq!(
            state_dir(Some(OsStr::new("/hf")), Some(xdg), Some(home), "probe").unwrap(),
            Path::new("/hf/recall/probe"),
            "HF_HOME comes first, as for the model cache"
        );
        assert_eq!(
            state_dir(None, Some(OsStr::new("relative")), Some(home), "probe").unwrap(),
            Path::new("/home/u/.cache/recall/probe"),
            "a relative XDG_CACHE_HOME is ignored"
        );
        assert_eq!(state_dir(None, None, None, "probe"), None);
    }
}
