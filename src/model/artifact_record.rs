use super::record::{record_key, warn_unless_missing, write_atomically};
use super::{ARTIFACT_NAMES, DegradedReason, ModelSpec};
use serde::{Deserialize, Serialize};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArtifactCheck {
    TrustRecord,
    HashAndRecord,
    HashOnly,
}

pub(crate) struct ResolvedArtifacts {
    pub(crate) root: PathBuf,
    pub(crate) trusted_record: Option<ArtifactRecord>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FileIdentity {
    dev: u64,
    ino: u64,
    size: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ctime_sec: i64,
    ctime_nsec: i64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordContents {
    artifacts: [FileIdentity; 2],
}

pub(super) fn current_identities(root: &Path) -> Option<[FileIdentity; 2]> {
    use std::os::unix::fs::MetadataExt;
    let read = |name| {
        let m = warn_unless_missing(fs::metadata(root.join(name)), |error| {
            tracing::warn!(%error, "could not read the model artifact file identities; the artifacts are hashed");
        })?;
        Some(FileIdentity {
            dev: m.dev(),
            ino: m.ino(),
            size: m.size(),
            mtime_sec: m.mtime(),
            mtime_nsec: m.mtime_nsec(),
            ctime_sec: m.ctime(),
            ctime_nsec: m.ctime_nsec(),
        })
    };
    let [model, tokenizer] = ARTIFACT_NAMES;
    Some([read(model)?, read(tokenizer)?])
}

pub(crate) struct ArtifactRecord(PathBuf);

impl ArtifactRecord {
    fn for_model(dir: &Path, root: &Path, spec: &ModelSpec) -> Self {
        let key = record_key([
            b"recall-artifact-record-v1".as_slice(),
            root.as_os_str().as_encoded_bytes(),
            spec.model_sha256.as_bytes(),
            spec.tokenizer_sha256.as_bytes(),
        ]);
        Self(dir.join(format!("{key}.json")))
    }

    fn vouches_for(&self, identities: &[FileIdentity; 2]) -> bool {
        warn_unless_missing(fs::read_to_string(&self.0), |error| {
            tracing::warn!(%error, "could not read the model artifact record; the artifacts are hashed");
        })
        .and_then(|text| serde_json::from_str::<RecordContents>(&text).ok())
        .is_some_and(|contents| contents.artifacts == *identities)
    }

    fn write(&self, artifacts: [FileIdentity; 2]) {
        let written = serde_json::to_string(&RecordContents { artifacts })
            .map_err(io::Error::other)
            .and_then(|json| write_atomically(&self.0, &json));
        if let Err(error) = written {
            tracing::warn!(%error, "could not record the verified model artifacts");
        }
    }

    pub(crate) fn clear(&self) {
        warn_unless_missing(fs::remove_file(&self.0), |error| {
            tracing::warn!(%error, "could not clear the model artifact record");
        });
    }
}

pub(crate) fn resolve_artifacts(
    check: ArtifactCheck,
    root: &Path,
    spec: &ModelSpec,
    record_dir: Option<&Path>,
    hash: impl FnOnce(&Path, &ModelSpec) -> anyhow::Result<bool>,
) -> Result<ResolvedArtifacts, DegradedReason> {
    let resolved = |trusted_record| ResolvedArtifacts {
        root: root.to_owned(),
        trusted_record,
    };
    let record = record_dir.map(|dir| ArtifactRecord::for_model(dir, root, spec));
    let before = record
        .as_ref()
        .filter(|_| check != ArtifactCheck::HashOnly)
        .and_then(|_| current_identities(root));
    if check == ArtifactCheck::TrustRecord
        && let (Some(trusted), Some(identities)) = (&record, &before)
        && trusted.vouches_for(identities)
    {
        tracing::debug!("artifact sha256 skipped: the files are unchanged since they passed");
        return Ok(resolved(record));
    }
    let present = hash(root, spec).map_err(|error| {
        if check != ArtifactCheck::HashOnly {
            tracing::warn!(%error, "model artifact validation failed");
        }
        if let Some(record) = &record {
            record.clear();
        }
        DegradedReason::ProbeFailed
    })?;
    if !present {
        return Err(DegradedReason::NotInstalled);
    }
    if let (Some(record), Some(before)) = (&record, before)
        && current_identities(root) == Some(before)
    {
        record.write(before);
    }
    Ok(resolved(None))
}

#[cfg(test)]
#[path = "artifact_record_tests.rs"]
mod tests;
