use crate::db::read_scalar;
use crate::error::RecallError;
use crate::{
    embedding::{EMBEDDING_DIMS, Embed},
    native::{Gemma, MAX_TOKENS, gpu_available},
};
use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::{
    env,
    ffi::OsString,
    fmt, fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{self, Command, Stdio},
    sync::{Arc, OnceLock},
    thread,
    time::{Duration, Instant},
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
pub(crate) use probe_record::ProbeRecords;
use record::host_state_dir;

const ARTIFACT_NAMES: [&str; 2] = ["model.gguf", "tokenizer.json"];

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
    pub max_tokens: usize,
    pub overlap_tokens: usize,
    pub query_prefix: String,
    pub document_prefix: String,
    pub pooling: String,
    pub implementation: String,
    pub backend_revision: String,
    pub bindings_revision: String,
}
impl Default for ModelSpec {
    fn default() -> Self {
        Self {
            model_id: "embeddinggemma-2-bf16".into(),
            revision: "bfcd298762cc34d0357ece5ebdd31791a3a374d8".into(),
            model_url: "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/bfcd298762cc34d0357ece5ebdd31791a3a374d8/embeddinggemma-2-BF16.gguf".into(),
            model_sha256: "68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216".into(),
            tokenizer_revision: "914f7f89142e33e77833254d9c9b90c3cef7303b".into(),
            tokenizer_url: "https://huggingface.co/google/embeddinggemma-2/resolve/914f7f89142e33e77833254d9c9b90c3cef7303b/tokenizer.json".into(),
            tokenizer_sha256: "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4".into(),
            dimensions: EMBEDDING_DIMS,
            max_tokens: MAX_TOKENS,
            overlap_tokens: 2048,
            query_prefix: "task: search result | query: ".into(),
            document_prefix: "title: none | text: ".into(),
            pooling: "mean-l2-noncausal".into(),
            implementation: "recall-gemma-llama-v1".into(),
            backend_revision: "ee4671584cbb7da8a281e7ee846c61083fb63f58".into(),
            bindings_revision: "849e04446cb7b6a1fe3cee650e635a081ec072be".into(),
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
            self.dimensions == EMBEDDING_DIMS
                && self.max_tokens == MAX_TOKENS
                && self.overlap_tokens == 2048,
            "unsupported model dimensions or token splitting contract"
        );
        ensure!(
            self.pooling == "mean-l2-noncausal" && self.implementation == "recall-gemma-llama-v1",
            "unsupported encoder implementation or pooling"
        );
        ensure!(
            self.backend_revision == "ee4671584cbb7da8a281e7ee846c61083fb63f58"
                && self.bindings_revision == "849e04446cb7b6a1fe3cee650e635a081ec072be",
            "manifest requires a different encoder backend; use its matching binary"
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
        "a unit test reached the host's model cache, where it would hash the real model and start \
         the probe from the test binary; pass the command a FakeHost or a readiness \
         closure, or stage a model with RECALL_MODEL_DIR"
    );
    cache::cache_dir(selected())
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DegradedReason {
    #[error("model not installed")]
    NotInstalled,
    #[error("model probe failed")]
    ProbeFailed,
    #[error("backend unavailable")]
    BackendUnavailable,
}
pub const DOWNLOAD_COMMAND: &str = "recall model download";
impl DegradedReason {
    pub fn user_note(self) -> String {
        match self {
            DegradedReason::NotInstalled => format!(
                "embedding model not installed; run `{DOWNLOAD_COMMAND}` to enable semantic search"
            ),
            DegradedReason::ProbeFailed | DegradedReason::BackendUnavailable => {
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

pub fn handle_probe_if_needed() {
    if env::var_os("__RECALL_GEMMA_PROBE").is_none() {
        return;
    }
    let result = (|| -> Result<()> {
        let spec: ModelSpec = serde_json::from_str(&env::var("__RECALL_GEMMA_SPEC")?)?;
        spec.validate()?;
        SELECTED
            .set(spec)
            .map_err(|_| anyhow::anyhow!("model already selected"))?;
        if !gpu_available()? {
            process::exit(2);
        }
        let artifacts = probe_artifacts(env::var_os("__RECALL_GEMMA_ARTIFACTS"))?;
        self_check(load_verified(&artifacts)?.as_ref())
    })();
    process::exit(if result.is_ok() { 0 } else { 1 });
}
fn probe_artifacts(root: Option<OsString>) -> Result<PathBuf> {
    root.map(PathBuf::from)
        .context("probe started without __RECALL_GEMMA_ARTIFACTS")
}
fn probe_command(exe: &Path, verified_root: &Path, spec: &str) -> Command {
    let mut command = Command::new(exe);
    command
        .env("__RECALL_GEMMA_PROBE", "1")
        .env("__RECALL_GEMMA_SPEC", spec)
        .env("__RECALL_GEMMA_ARTIFACTS", verified_root);
    command
}
fn probe(verified_root: &Path) -> Result<bool> {
    let spec = serde_json::to_string(selected())?;
    let mut command = probe_command(&env::current_exe()?, verified_root, &spec);
    run_probe(&mut command, Duration::from_secs(30))
}

fn run_probe(command: &mut Command, timeout: Duration) -> Result<bool> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait()? {
            if status.code() == Some(2) {
                return Ok(false);
            }
            ensure!(status.success(), "isolated model probe failed");
            return Ok(true);
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("isolated model probe timed out")
        }
        thread::sleep(Duration::from_millis(10));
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
    Ok(Arc::new(Gemma::load(
        &root.join("model.gguf"),
        &root.join("tokenizer.json"),
        selected().clone(),
    )?))
}

type ResolveArtifacts<'a> =
    &'a (dyn Fn(ArtifactCheck) -> Result<ResolvedArtifacts, DegradedReason> + Sync);

pub(crate) type EmbedderLoad = Result<Arc<dyn Embed>, DegradedReason>;

pub(crate) struct ModelHost<'a> {
    pub(crate) resolve_when_needed: ResolveArtifacts<'a>,
    pub(crate) probe_records: &'a (dyn Fn() -> Option<ProbeRecords> + Sync),
    pub(crate) probe: &'a (dyn Fn(&Path) -> Result<bool> + Sync),
    pub(crate) gpu_available: &'a (dyn Fn() -> Result<bool> + Sync),
    pub(crate) open_model: &'a (dyn Fn(&Path) -> Result<Arc<dyn Embed>> + Sync),
}

impl ModelHost<'_> {
    pub(crate) fn load_probing(&self) -> EmbedderLoad {
        self.load(ArtifactCheck::HashAndRecord)
    }

    pub(crate) fn load_cached(&self) -> EmbedderLoad {
        self.load(ArtifactCheck::TrustRecord)
    }

    fn load(&self, check: ArtifactCheck) -> EmbedderLoad {
        let artifacts = (self.resolve_when_needed)(check)?;
        let records = (self.probe_records)();
        let load_model = |available: bool| {
            if !available {
                return Err(DegradedReason::BackendUnavailable);
            }
            timed("model load", || (self.open_model)(&artifacts.root))
                .map_err(probe_failure("model load"))
        };
        let check_parent = |model: &dyn Embed| timed("self-check embedding", || self_check(model));
        let invalidate = |record: Option<&ProbeRecords>| {
            if let Some(record) = record {
                record.clear();
            }
            if let Some(record) = &artifacts.trusted_record {
                record.clear();
            }
        };

        if check == ArtifactCheck::TrustRecord
            && let Some(record) = &records
            && let Some(marker) = record.try_skipping()
        {
            tracing::debug!("isolated model probe skipped: this environment already passed it");
            let loaded = timed("gpu check", self.gpu_available)
                .map_err(probe_failure("gpu check"))
                .and_then(load_model)
                .and_then(|model| {
                    check_parent(model.as_ref()).map_err(probe_failure("model self-check"))?;
                    Ok(model)
                });
            marker.finish();
            return loaded.inspect_err(|_| invalidate(Some(record)));
        }

        let record = records.as_ref().filter(|record| !record.no_skip());
        tracing::debug!("starting the isolated model probe");
        let model = timed("isolated probe", || (self.probe)(&artifacts.root))
            .map_err(probe_failure("model probe"))
            .and_then(load_model)
            .inspect_err(|_| invalidate(record))?;
        if let Some(record) = record {
            match check_parent(model.as_ref()) {
                Ok(()) => record.record_success(),
                Err(error) => {
                    tracing::warn!(%error, "parent model self-check failed");
                    invalidate(Some(record));
                }
            }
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
    probe_records: &|| ProbeRecords::host(&selected().identity()),
    probe: &probe,
    gpu_available: &gpu_available,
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
        probe(&root)
    })
}

pub(crate) fn verify_download(
    download: Result<()>,
    probe: impl FnOnce() -> Result<bool>,
) -> Result<(), RecallError> {
    download.map_err(|e| RecallError::TempFailure(format!("model download failed: {e}")))?;
    match probe() {
        Ok(true) => Ok(()),
        Ok(false) => Err(RecallError::Internal("backend unavailable".into())),
        Err(e) => Err(RecallError::TempFailure(format!("model probe failed: {e}"))),
    }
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
