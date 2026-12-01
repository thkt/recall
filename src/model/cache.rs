use super::{ModelSpec, digest_hex, hash_file, install_artifact, publish_artifact};
use anyhow::{Result, ensure};
use reqwest::blocking::Client;
use sha2::{Digest, Sha256};
use std::{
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
    digest_hex(&Sha256::digest(format!(
        "{}\n{}\n",
        spec.model_sha256, spec.tokenizer_sha256
    )))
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

fn legacy_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    // Legacy artifacts also used a working-directory cache when HOME was unset.
    for base in cache_bases(Some(env::var_os("HOME").unwrap_or_default())) {
        for path in [base.join("embedding-models"), base.join("recall/models")] {
            if let Ok(entries) = fs::read_dir(path) {
                dirs.extend(entries.flatten().map(|entry| entry.path()));
            }
        }
    }
    dirs.sort();
    dirs.dedup();
    dirs
}

fn artifacts(spec: &ModelSpec) -> [(&str, &str, &str); 2] {
    [
        ("model.gguf", &spec.model_url, &spec.model_sha256),
        (
            "tokenizer.json",
            &spec.tokenizer_url,
            &spec.tokenizer_sha256,
        ),
    ]
}

fn has_artifact_pair(root: &Path, spec: &ModelSpec) -> bool {
    artifacts(spec)
        .iter()
        .all(|(name, _, _)| root.join(name).is_file())
}

fn validate_at(root: &Path, spec: &ModelSpec) -> Result<Option<PathBuf>> {
    if !has_artifact_pair(root, spec) {
        return Ok(None);
    }
    for (name, _, expected) in artifacts(spec) {
        ensure!(
            hash_file(&root.join(name))? == expected,
            "{name} checksum mismatch"
        );
    }
    Ok(Some(root.to_path_buf()))
}

fn lock_cache(root: &Path) -> Result<fs::File> {
    fs::create_dir_all(root)?;
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let lock = options.open(root.join(".install.lock"))?;
    // why-not: never unlink the lock file; every waiter must lock the same inode
    lock.lock()?;
    Ok(lock)
}

fn reuse_artifact(root: &Path, name: &str, expected: &str, legacy: &[PathBuf]) -> Result<bool> {
    for dir in legacy {
        let source = dir.join(name);
        if !source.is_file() || hash_file(&source).ok().as_deref() != Some(expected) {
            continue;
        }
        let temporary = root.join(format!(".{name}.{}.reuse", process::id()));
        match fs::hard_link(&source, &temporary) {
            Ok(()) => {
                publish_artifact(&temporary, &root.join(name), expected, "legacy", || Ok(()))?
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

pub(super) fn cached_artifacts(spec: &ModelSpec, root: &Path) -> Result<Option<PathBuf>> {
    if env::var_os("RECALL_MODEL_DIR").is_some() || has_artifact_pair(root, spec) {
        return validate_at(root, spec);
    }
    let legacy = legacy_dirs();
    if !legacy.is_empty() {
        let _lock = lock_cache(root)?;
        for (name, _, expected) in artifacts(spec) {
            if !root.join(name).is_file() {
                reuse_artifact(root, name, expected, &legacy)?;
            }
        }
    }
    validate_at(root, spec)
}

pub(super) fn download_artifacts(spec: &ModelSpec, root: &Path) -> Result<()> {
    let legacy = if env::var_os("RECALL_MODEL_DIR").is_some() {
        Vec::new()
    } else {
        legacy_dirs()
    };
    download_artifacts_at(root, spec, &legacy)
}

pub(super) fn download_artifacts_at(
    root: &Path,
    spec: &ModelSpec,
    legacy: &[PathBuf],
) -> Result<()> {
    let _lock = lock_cache(root)?;
    let mut client: Option<Client> = None;
    for (name, url, expected) in artifacts(spec) {
        let destination = root.join(name);
        if destination.is_file() && hash_file(&destination)? == expected {
            continue;
        }
        if reuse_artifact(root, name, expected, legacy)? {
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
