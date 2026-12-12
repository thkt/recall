use super::{ARTIFACT_NAMES, ModelSpec, hash_file, install_artifact, sha256_hex, verify_checksum};
use crate::runtime::private_file_options;
use anyhow::Result;
use reqwest::blocking::Client;
use std::{
    env, fs,
    path::{Path, PathBuf},
    time::Duration,
};

fn cache_base() -> Option<PathBuf> {
    env::var_os("HF_HOME")
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .filter(|path| path.is_absolute())
        })
        .or_else(|| env::var_os("HOME").map(|home| Path::new(&home).join(".cache")))
}

pub(super) fn verified_artifacts_dir() -> Option<PathBuf> {
    Some(cache_base()?.join("recall/verified-artifacts"))
}

fn artifact_identity(spec: &ModelSpec) -> String {
    sha256_hex(format!(
        "{}\n{}\n",
        spec.model_sha256, spec.tokenizer_sha256
    ))
}

pub(super) fn cache_dir(spec: &ModelSpec) -> PathBuf {
    env::var_os("RECALL_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            cache_base()
                .unwrap_or_else(|| ".cache".into())
                .join("embedding-models")
                .join(artifact_identity(spec))
        })
}

fn artifacts(spec: &ModelSpec) -> [(&str, &str, &str); 2] {
    let [weights, tokenizer] = ARTIFACT_NAMES;
    [
        (weights, &spec.model_url, &spec.model_sha256),
        (tokenizer, &spec.tokenizer_url, &spec.tokenizer_sha256),
    ]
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

pub(super) fn cached_artifacts(spec: &ModelSpec, root: &Path) -> Result<bool> {
    if !ARTIFACT_NAMES.iter().all(|name| root.join(name).is_file()) {
        return Ok(false);
    }
    for (name, _, expected) in artifacts(spec) {
        verify_checksum(&root.join(name), expected, name)?;
    }
    Ok(true)
}

pub(super) fn download_artifacts(spec: &ModelSpec, root: &Path) -> Result<()> {
    let _lock = lock_cache(root)?;
    let mut client: Option<Client> = None;
    for (name, url, expected) in artifacts(spec) {
        let destination = root.join(name);
        if destination.is_file() && hash_file(&destination)? == expected {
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
