use crate::db::read_scalar;
use crate::error::RecallError;
use crate::{
    embedding::{EMBEDDING_DIMS, Embed},
    static_embedding::StaticEmbedding,
};
use anyhow::{Result, ensure};
use rusqlite::{Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
#[cfg(test)]
use std::env;
use std::{
    fmt, fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process,
    sync::{Arc, OnceLock},
    time::Instant,
};

mod artifact_record;
mod cache;
mod digest;
pub(crate) use digest::hash_file;
use digest::sha256_hex;
mod probe_record;
mod record;
pub(crate) mod resident;
use artifact_record::resolve_artifacts;
pub(crate) use artifact_record::{ArtifactCheck, ResolvedArtifacts};
use record::host_state_dir;

const ARTIFACT_NAMES: [&str; 2] = ["model.safetensors", "tokenizer.json"];
const POOLING: &str = "sum-l2-including-unk";
const IMPLEMENTATION: &str = "recall-static-safetensors-f16-v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    pub model_id: String,
    pub revision: String,
    pub model_url: String,
    pub model_sha256: String,
    pub tokenizer_revision: String,
    pub tokenizer_url: String,
    pub tokenizer_sha256: String,
    pub dimensions: usize,
    pub query_prefix: String,
    pub document_prefix: String,
    pub pooling: String,
    pub implementation: String,
}
impl Default for ModelSpec {
    fn default() -> Self {
        Self {
            model_id: "bekko-static-embedding-v1".into(),
            revision: "c18167b8f244c1bc6de21ce9b710bac8a29c4615".into(),
            model_url: "https://huggingface.co/hotchpotch/bekko-static-embedding-v1/resolve/c18167b8f244c1bc6de21ce9b710bac8a29c4615/model.safetensors".into(),
            model_sha256: "586e165a868f306822174e8110020fa8759577cc62a537a702941747732858f8".into(),
            tokenizer_revision: "c18167b8f244c1bc6de21ce9b710bac8a29c4615".into(),
            tokenizer_url: "https://huggingface.co/hotchpotch/bekko-static-embedding-v1/resolve/c18167b8f244c1bc6de21ce9b710bac8a29c4615/tokenizer.json".into(),
            tokenizer_sha256: "308823060352e35bf9fff6b42ef343f31cc68fa800e284568cc44e9cc0f70a73".into(),
            dimensions: EMBEDDING_DIMS,
            query_prefix: String::new(),
            document_prefix: String::new(),
            pooling: POOLING.into(),
            implementation: IMPLEMENTATION.into(),
        }
    }
}
impl ModelSpec {
    pub fn validate(&self) -> Result<()> {
        for hash in [&self.model_sha256, &self.tokenizer_sha256] {
            ensure!(
                hash.len() == 64
                    && hash
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "artifact SHA256 must be 64 lowercase hex characters"
            );
        }
        for revision in [&self.revision, &self.tokenizer_revision] {
            ensure!(
                revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()),
                "model revisions must be pinned full commit IDs"
            );
        }
        ensure!(!self.model_id.is_empty(), "model_id must not be empty");
        ensure!(
            self.dimensions == EMBEDDING_DIMS,
            "unsupported model dimensions"
        );
        ensure!(
            self.pooling == POOLING && self.implementation == IMPLEMENTATION,
            "unsupported encoder implementation or pooling"
        );
        for url in [&self.model_url, &self.tokenizer_url] {
            ensure!(
                url.starts_with("https://"),
                "artifact downloads require HTTPS"
            );
        }
        Ok(())
    }
    pub fn identity(&self) -> String {
        sha256_hex(serde_json::to_vec(self).expect("model spec is serializable"))
    }
}

static SELECTED: OnceLock<ModelSpec> = OnceLock::new();
pub fn selected() -> &'static ModelSpec {
    SELECTED.get_or_init(ModelSpec::default)
}
pub fn select(path: Option<&Path>) -> Result<()> {
    let spec = match path {
        Some(path) => serde_json::from_reader(fs::File::open(path)?)?,
        None => ModelSpec::default(),
    };
    spec.validate()?;
    match SELECTED.set(spec) {
        Ok(()) => Ok(()),
        Err(spec) if selected().identity() == spec.identity() => Ok(()),
        Err(_) => anyhow::bail!("a different model is already selected in this process"),
    }
}
pub fn cache_dir() -> PathBuf {
    #[cfg(test)]
    assert!(
        env::var_os("RECALL_MODEL_DIR").is_some(),
        "a unit test reached the host's model cache, where it would hash the real model; pass \
         the command a FakeHost or a readiness closure, or stage a model with RECALL_MODEL_DIR"
    );
    cache::cache_dir(selected())
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DegradedReason {
    #[error("model not installed")]
    NotInstalled,
    #[error("model probe failed")]
    ProbeFailed,
}
pub const DOWNLOAD_COMMAND: &str = "recall model download";
impl DegradedReason {
    pub fn user_note(self) -> String {
        match self {
            DegradedReason::NotInstalled => format!(
                "embedding model not installed; run `{DOWNLOAD_COMMAND}` to enable semantic search"
            ),
            DegradedReason::ProbeFailed => {
                "embedding model unavailable; results from text search only".into()
            }
        }
    }

    pub fn log_load_failure(&self) {
        if *self != Self::NotInstalled {
            tracing::warn!(reason = %self, stage="embedder load", "semantic search unavailable");
        }
    }
}
pub fn probe_failure<E: fmt::Display>(stage: &'static str) -> impl FnOnce(E) -> DegradedReason {
    move |e| {
        tracing::warn!(error=%e,stage,"model operation failed");
        DegradedReason::ProbeFailed
    }
}

pub(crate) fn timed<T>(stage: &'static str, run: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let result = run();
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    tracing::debug!(stage, elapsed_ms, "model stage finished");
    result
}

fn self_check(model: &dyn Embed) -> Result<()> {
    let v = model.embed_query("model probe")?;
    ensure!(
        v.len() == EMBEDDING_DIMS && v.iter().all(|x| x.is_finite()),
        "invalid probe embedding"
    );
    Ok(())
}

fn load_verified(root: &Path) -> Result<Arc<dyn Embed>> {
    let spec = selected();
    Ok(Arc::new(StaticEmbedding::load(
        &root.join(ARTIFACT_NAMES[0]),
        &root.join(ARTIFACT_NAMES[1]),
        &spec.query_prefix,
        &spec.document_prefix,
    )?))
}

type ResolveArtifacts<'a> =
    &'a (dyn Fn(ArtifactCheck) -> Result<ResolvedArtifacts, DegradedReason> + Sync);

pub(crate) type EmbedderLoad = Result<Arc<dyn Embed>, DegradedReason>;

pub(crate) struct ModelHost<'a> {
    pub(crate) resolve_when_needed: ResolveArtifacts<'a>,
    pub(crate) open_model: &'a (dyn Fn(&Path) -> Result<Arc<dyn Embed>> + Sync),
}

impl ModelHost<'_> {
    pub(crate) fn load_rehashing(&self) -> EmbedderLoad {
        self.load(ArtifactCheck::HashAndRecord)
    }

    pub(crate) fn load_cached(&self) -> EmbedderLoad {
        self.load(ArtifactCheck::TrustRecord)
    }

    fn load(&self, check: ArtifactCheck) -> EmbedderLoad {
        let artifacts = (self.resolve_when_needed)(check)?;
        let invalidate = || {
            if let Some(record) = &artifacts.trusted_record {
                record.clear();
            }
        };
        let model = timed("model load", || (self.open_model)(&artifacts.root))
            .map_err(probe_failure("model load"))
            .inspect_err(|_| invalidate())?;
        if let Err(error) = timed("self-check embedding", || self_check(model.as_ref())) {
            tracing::warn!(%error, "model self-check failed");
            invalidate();
        }
        Ok(model)
    }

    pub(crate) fn artifacts_ready(&self) -> bool {
        (self.resolve_when_needed)(ArtifactCheck::HashOnly).is_ok()
    }
}

fn resolve_on_host(check: ArtifactCheck) -> Result<ResolvedArtifacts, DegradedReason> {
    let root = cache_dir();
    resolve_artifacts(
        check,
        &root,
        selected(),
        host_state_dir("verified-artifacts").as_deref(),
        |root, spec| timed("artifact sha256", || cache::cached_artifacts(spec, root)),
    )
}

pub(crate) const HOST: ModelHost<'static> = ModelHost {
    resolve_when_needed: &resolve_on_host,
    open_model: &load_verified,
};

fn verify_checksum(path: &Path, expected: &str, label: &str) -> Result<()> {
    ensure!(hash_file(path)? == expected, "{label} checksum mismatch");
    Ok(())
}

fn install_artifact(root: &Path, name: &str, expected: &str, mut reader: impl Read) -> Result<()> {
    let temp = root.join(format!(".{name}.{}.download", process::id()));
    record::publish_private_file(&temp, &root.join(name), |file| {
        io::copy(&mut reader, file)?;
        file.flush()?;
        file.sync_all()?;
        verify_checksum(&temp, expected, "download")
    })
    .map(drop)
}

pub(crate) fn download_and_verify_model() -> Result<(), RecallError> {
    let root = cache_dir();
    verify_download(cache::download_artifacts(selected(), &root), || {
        self_check(load_verified(&root)?.as_ref())
    })
}

pub(crate) fn verify_download(
    download: Result<()>,
    check: impl FnOnce() -> Result<()>,
) -> Result<(), RecallError> {
    download.map_err(|e| RecallError::TempFailure(format!("model download failed: {e}")))?;
    check().map_err(|e| RecallError::TempFailure(format!("model probe failed: {e}")))
}

#[derive(Debug, thiserror::Error)]
pub enum IndexIdentityError {
    #[error(
        "index embedding identity mismatch; use a separate --db-path for this model or select the matching --model-manifest"
    )]
    Mismatch,
    #[error(transparent)]
    Unreadable(#[from] rusqlite::Error),
}

pub fn check_index(conn: &Connection, fingerprint: &str) -> Result<(), IndexIdentityError> {
    let vectors: Option<String> = read_scalar(
        conn,
        "SELECT sql FROM sqlite_master WHERE name='vec_chunks' AND type='table'",
        [],
    )
    .optional()?;
    if vectors.is_some_and(|sql| !sql.contains(&format!("[{EMBEDDING_DIMS}]"))) {
        return Err(IndexIdentityError::Mismatch);
    }
    let has_identity: bool = read_scalar(
        conn,
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE name='embedding_identity' AND type='table')",
        [],
    )?;
    if has_identity {
        let saved: Option<String> = read_scalar(
            conn,
            "SELECT fingerprint FROM embedding_identity WHERE singleton=1",
            [],
        )
        .optional()?;
        if saved.as_deref() != Some(fingerprint) {
            return Err(IndexIdentityError::Mismatch);
        }
    }
    Ok(())
}
pub fn bind_index(conn: &mut Connection, spec: &ModelSpec) -> Result<()> {
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let manifest = serde_json::to_string(spec)?;
    let fingerprint = sha256_hex(&manifest);
    check_index(&tx, &fingerprint).map_err(|e| match e {
        IndexIdentityError::Unreadable(sqlite) => anyhow::Error::from(sqlite),
        refusal => refusal.into(),
    })?;
    tx.execute_batch("CREATE TABLE IF NOT EXISTS embedding_identity (singleton INTEGER PRIMARY KEY CHECK(singleton=1), fingerprint TEXT NOT NULL, manifest TEXT NOT NULL)")?;
    tx.execute(
        "INSERT OR IGNORE INTO embedding_identity VALUES(1,?1,?2)",
        [fingerprint, manifest],
    )?;
    tx.commit()?;
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests;
