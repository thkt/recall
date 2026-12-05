use super::{
    ARTIFACT_NAMES, ModelSpec, hash_file, install_artifact, record::publish_staged, sha256_hex,
    verify_checksum,
};
use crate::runtime::private_file_options;
use anyhow::Result;
use reqwest::blocking::Client;
use std::{
    collections::BTreeSet,
    env,
    ffi::OsString,
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
    process,
    time::Duration,
};

pub(super) fn cache_bases(home: Option<OsString>) -> impl Iterator<Item = PathBuf> {
    let hf = env::var_os("HF_HOME").map(PathBuf::from);
    let xdg = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute());
    hf.into_iter()
        .chain(xdg)
        .chain(home.into_iter().map(|home| Path::new(&home).join(".cache")))
}

pub(super) fn artifact_identity(spec: &ModelSpec) -> String {
    sha256_hex(format!(
        "{}\n{}\n",
        spec.model_sha256, spec.tokenizer_sha256
    ))
}

pub(super) fn cache_dir(spec: &ModelSpec) -> PathBuf {
    env::var_os("RECALL_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            cache_bases(env::var_os("HOME"))
                .next()
                .unwrap_or_else(|| ".cache".into())
                .join("embedding-models")
                .join(artifact_identity(spec))
        })
}

fn legacy_dirs_if(needed: impl FnOnce() -> bool) -> BTreeSet<PathBuf> {
    let mut dirs = BTreeSet::new();
    if env::var_os("RECALL_MODEL_DIR").is_some() || !needed() {
        return dirs;
    }
    for base in cache_bases(Some(env::var_os("HOME").unwrap_or_default())) {
        for path in [base.join("embedding-models"), base.join("recall/models")] {
            if let Ok(entries) = fs::read_dir(path) {
                dirs.extend(entries.flatten().map(|entry| entry.path()));
            }
        }
    }
    dirs
}

fn artifacts(spec: &ModelSpec) -> [(&str, &str, &str); 2] {
    let [weights, tokenizer] = ARTIFACT_NAMES;
    [
        (weights, &spec.model_url, &spec.model_sha256),
        (tokenizer, &spec.tokenizer_url, &spec.tokenizer_sha256),
    ]
}

fn has_artifact_pair(root: &Path) -> bool {
    ARTIFACT_NAMES.iter().all(|name| root.join(name).is_file())
}

fn lock_cache(root: &Path) -> Result<fs::File> {
    fs::create_dir_all(root)?;
    let lock = private_file_options()
        .read(true)
        .create(true)
        .truncate(false)
        .open(root.join(".install.lock"))?;
    // why-not: never unlink the lock file; every waiter must lock the same inode
    lock.lock()?;
    Ok(lock)
}

fn reuse_artifact(
    root: &Path,
    name: &str,
    expected: &str,
    legacy: &BTreeSet<PathBuf>,
) -> Result<bool> {
    for dir in legacy {
        let source = dir.join(name);
        if !source.is_file() || hash_file(&source).ok().as_deref() != Some(expected) {
            continue;
        }
        let temporary = root.join(format!(".{name}.{}.reuse", process::id()));
        match fs::hard_link(&source, &temporary) {
            Ok(()) => {
                let verified = verify_checksum(&temporary, expected, "legacy");
                publish_staged(&temporary, &root.join(name), verified)?
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                return Err(error.into());
            }
            Err(_) => install_artifact(root, name, expected, fs::File::open(source)?)?,
        }
        return Ok(true);
    }
    Ok(false)
}

pub(super) fn cached_artifacts(spec: &ModelSpec, root: &Path) -> Result<bool> {
    let legacy = legacy_dirs_if(|| !has_artifact_pair(root));
    if !legacy.is_empty() {
        let _lock = lock_cache(root)?;
        for (name, _, expected) in artifacts(spec) {
            if !root.join(name).is_file() {
                reuse_artifact(root, name, expected, &legacy)?;
            }
        }
    }
    if !has_artifact_pair(root) {
        return Ok(false);
    }
    for (name, _, expected) in artifacts(spec) {
        verify_checksum(&root.join(name), expected, name)?;
    }
    Ok(true)
}

pub(super) fn download_artifacts(spec: &ModelSpec, root: &Path) -> Result<()> {
    let legacy = legacy_dirs_if(|| true);
    let _lock = lock_cache(root)?;
    let mut client: Option<Client> = None;
    for (name, url, expected) in artifacts(spec) {
        let destination = root.join(name);
        if (destination.is_file() && hash_file(&destination)? == expected)
            || reuse_artifact(root, name, expected, &legacy)?
        {
            continue;
        }
        let client = match &client {
            Some(client) => client,
            None => client.insert(
                Client::builder()
                    .timeout(Duration::from_secs(600))
                    .build()?,
            ),
        };
        install_artifact(
            root,
            name,
            expected,
            client.get(url).send()?.error_for_status()?,
        )?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "cache_tests.rs"]
mod tests;
