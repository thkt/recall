#![cfg(test)]
use super::*;
use crate::db::setup_test_db;
use crate::embedder::MockEmbedder;
use crate::error::error_envelope;
use crate::test_support::seed_healthy_index;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::sync::{Mutex, PoisonError};
#[test]
fn checksum_format_and_the_persisted_identity_of_the_spec_fields_in_their_order_survive_digest_updates()
 {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("artifact");
    for (bytes, expected) in [
        (
            Vec::new(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc".to_vec(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            vec![b'a'; 1024 * 1024 + 1],
            "4a3f0c0c213adea174f9a3d4c13177315b588bdb2e9c1012d3d0bf0453ca0f6a",
        ),
    ] {
        fs::write(&path, bytes).unwrap();
        assert_eq!(hash_file(&path).unwrap(), expected);
    }
    assert_eq!(
        ModelSpec::default().identity(),
        "2af2d2da81d827b88831ac2c7a9a52438d9d917daa4b99f5f45b4005867d265e"
    );
}

#[test]
fn process_model_selection_is_idempotent_and_cannot_change_mid_run() {
    let original = selected().clone();
    select(None).unwrap();
    select(None).unwrap();
    let mut next = original.clone();
    next.document_prefix.push_str("candidate ");
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("candidate.json");
    fs::write(&path, serde_json::to_vec(&next).unwrap()).unwrap();
    assert!(
        select(Some(&path))
            .unwrap_err()
            .to_string()
            .contains("already selected")
    );
    assert_eq!(selected().identity(), original.identity());
}
#[cfg(unix)]
#[test]
fn probe_distinguishes_success_unavailable_failure_and_reaps_timeouts() {
    for (script, expected) in [
        ("exit 0", Some(true)),
        ("exit 2", Some(false)),
        ("exit 1", None),
    ] {
        let actual = run_probe(
            Command::new("/bin/sh").args(["-c", script]),
            Duration::from_secs(1),
        );
        match expected {
            Some(value) => assert_eq!(actual.unwrap(), value),
            None => assert!(actual.unwrap_err().to_string().contains("probe failed")),
        }
    }
    let dir = tempfile::TempDir::new().unwrap();
    let pid_file = dir.path().join("pid");
    let mut cmd = Command::new("/bin/sh");
    cmd.args(["-c", "echo $$ > \"$1\"; exec sleep 60", "probe"])
        .arg(&pid_file);
    let result = run_probe(&mut cmd, Duration::from_millis(200));
    assert!(result.unwrap_err().to_string().contains("timed out"));
    let pid = fs::read_to_string(pid_file).unwrap();
    assert!(
        !Command::new("/bin/kill")
            .args(["-0", pid.trim()])
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success(),
        "timed-out child must have been killed and reaped before returning"
    );
    assert!(
        run_probe(
            &mut Command::new(dir.path().join("absent")),
            Duration::from_secs(1)
        )
        .is_err()
    );
}
#[test]
#[should_panic(expected = "a unit test reached the host's model cache")]
fn a_unit_test_that_reads_the_model_cache_without_a_staged_model_fails() {
    let _ = resolve_on_host(ArtifactCheck::HashOnly);
}
#[test]
#[ignore = "requires explicitly staged public model artifacts"]
fn public_model_contract_cache_and_loader() {
    assert!(env::var_os("RECALL_MODEL_DIR").is_some());
    let artifacts = resolve_on_host(ArtifactCheck::HashOnly).unwrap();
    assert!(artifacts.root.join("model.gguf").is_file());
    let model = load_verified(&artifacts.root).unwrap();
    assert_eq!(
        model
            .embed_query("public cache verification")
            .unwrap()
            .len(),
        768
    );
    assert!(gpu_available().is_ok());
}
#[test]
fn install_retries_after_checksum_and_stream_errors_without_replacing_the_previous_artifact() {
    struct Failed;
    impl Read for Failed {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("interrupted download"))
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("model.gguf");
    let bytes = b"verified weights";
    let digest = digest_hex(&Sha256::digest(bytes));
    let install =
        |stream: &mut dyn Read| install_artifact(dir.path(), "model.gguf", &digest, stream);
    let temp = dir
        .path()
        .join(format!(".model.gguf.{}.download", process::id()));
    fs::write(&temp, b"someone else").unwrap();
    let collision = install(&mut bytes.as_slice()).unwrap_err();
    assert_eq!(
        collision.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(fs::read(&temp).unwrap(), b"someone else");
    assert!(!dest.exists());
    fs::remove_file(temp).unwrap();

    fs::write(&dest, b"old").unwrap();
    let mut interrupted = bytes.as_slice().chain(Failed);
    for (stream, error) in [
        (
            &mut b"wrong".as_slice() as &mut dyn Read,
            "download checksum mismatch",
        ),
        (&mut interrupted, "interrupted download"),
    ] {
        assert_eq!(install(stream).unwrap_err().to_string(), error);
        assert_eq!(fs::read(&dest).unwrap(), b"old");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }
    install(&mut bytes.as_slice()).unwrap();
    #[cfg(unix)]
    assert_eq!(fs::metadata(&dest).unwrap().mode() & 0o077, 0);
    assert_eq!(fs::read(dest).unwrap(), bytes);
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}
#[test]
fn binding_an_index_whose_identity_cannot_be_read_exits_as_an_io_failure() {
    let mut c = Connection::open_in_memory().unwrap();
    c.execute_batch(
        "CREATE TABLE embedding_identity(singleton INTEGER PRIMARY KEY, manifest TEXT)",
    )
    .unwrap();

    let err = bind_index(&mut c, &ModelSpec::default()).unwrap_err();

    assert_eq!(
        (error_envelope(&err).exit_code(), err.to_string()),
        (
            process::ExitCode::from(74),
            "no such column: fingerprint in SELECT fingerprint FROM embedding_identity WHERE singleton=1 at offset 7".to_owned()
        )
    );
}
#[test]
fn changing_an_encoder_field_preserves_the_previous_index_and_binds_a_new_one() {
    let old = ModelSpec::default();
    let (_dir, mut saved) = setup_test_db();
    bind_index(&mut saved, &old).unwrap();
    seed_healthy_index(&saved);
    let saved_bytes = |c: &Connection| {
        c.query_row(
            "SELECT embedding FROM vec_chunks WHERE chunk_id=1 AND sub_idx=0",
            [],
            |r| r.get::<_, Vec<u8>>(0),
        )
        .unwrap()
    };
    let original = saved_bytes(&saved);
    let changes: [fn(&mut ModelSpec); 5] = [
        |s| s.model_sha256 = "0".repeat(64),
        |s| s.tokenizer_sha256 = "1".repeat(64),
        |s| s.query_prefix.push_str("new "),
        |s| s.document_prefix.push_str("next "),
        |s| s.revision = "2".repeat(40),
    ];
    for change in changes {
        let mut next = old.clone();
        change(&mut next);
        next.validate().unwrap();
        assert!(bind_index(&mut saved, &next).is_err_and(|error| matches!(
            error.downcast_ref(),
            Some(IndexIdentityError::Mismatch)
        )));
        check_index(&saved, &old).unwrap();
        bind_index(&mut saved, &old).unwrap();
        assert_eq!(saved_bytes(&saved), original);

        let mut new = Connection::open_in_memory().unwrap();
        bind_index(&mut new, &next).unwrap();
        check_index(&new, &next).unwrap();
        assert!(matches!(
            check_index(&new, &old),
            Err(IndexIdentityError::Mismatch)
        ));
    }
}

#[test]
fn probe_child_uses_the_parent_verified_root_without_rehashing() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("model.gguf"), b"not the pinned bytes").unwrap();
    fs::write(dir.path().join("tokenizer.json"), b"{}").unwrap();
    let command = probe_command(Path::new("/bin/recall"), dir.path(), "{}");
    let handed = command
        .get_envs()
        .find(|(key, _)| *key == "__RECALL_GEMMA_ARTIFACTS")
        .and_then(|(_, value)| value.map(OsString::from));
    assert_eq!(probe_artifacts(handed).unwrap(), dir.path());
    assert!(
        probe_artifacts(None)
            .unwrap_err()
            .to_string()
            .contains("__RECALL_GEMMA_ARTIFACTS")
    );
}

#[derive(Clone, Copy)]
pub(crate) enum CachedArtifacts {
    Verified,
    NotInstalled,
    Corrupt,
}

pub(crate) struct SharedCell<T>(Mutex<T>);

impl<T: Copy> SharedCell<T> {
    pub(crate) fn new(value: T) -> Self {
        Self(Mutex::new(value))
    }

    pub(crate) fn get(&self) -> T {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn set(&self, value: T) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = value;
    }
}

pub(crate) struct FakeHost {
    pub(crate) artifacts: SharedCell<CachedArtifacts>,
    pub(crate) probe_result: fn() -> Result<bool>,
    pub(crate) gpu: fn() -> Result<bool>,
    pub(crate) model: fn() -> Result<Arc<dyn Embed>>,
    pub(crate) probes: SharedCell<usize>,
    pub(crate) loads: SharedCell<usize>,
}

impl FakeHost {
    pub(crate) fn healthy() -> Self {
        Self {
            artifacts: SharedCell::new(CachedArtifacts::Verified),
            probe_result: || Ok(true),
            gpu: || Ok(true),
            model: || Ok(Arc::new(MockEmbedder::new())),
            probes: SharedCell::new(0),
            loads: SharedCell::new(0),
        }
    }

    pub(crate) fn not_installed() -> Self {
        Self {
            artifacts: SharedCell::new(CachedArtifacts::NotInstalled),
            ..Self::healthy()
        }
    }

    pub(crate) fn install(&self) {
        self.artifacts.set(CachedArtifacts::Verified);
    }

    pub(crate) fn serve<R>(
        &self,
        root: &Path,
        records_dir: &Path,
        f: impl FnOnce(&ModelHost<'_>) -> R,
    ) -> R {
        let resolve = |_: ArtifactCheck| match self.artifacts.get() {
            CachedArtifacts::NotInstalled => Err(DegradedReason::NotInstalled),
            CachedArtifacts::Corrupt => Err(DegradedReason::ProbeFailed),
            CachedArtifacts::Verified => Ok(ResolvedArtifacts {
                root: root.to_path_buf(),
                trusted_record: None,
            }),
        };
        self.serve_resolving(&resolve, records_dir, f)
    }

    pub(crate) fn serve_resolving<R>(
        &self,
        resolve: ResolveArtifacts<'_>,
        records_dir: &Path,
        f: impl FnOnce(&ModelHost<'_>) -> R,
    ) -> R {
        let probe = |_: &Path| {
            self.probes.set(self.probes.get() + 1);
            (self.probe_result)()
        };
        let load = |_: &Path| {
            self.loads.set(self.loads.get() + 1);
            (self.model)()
        };
        f(&ModelHost {
            resolve_when_needed: resolve,
            probe_records: &|| {
                Some(ProbeRecords::new(
                    records_dir.to_path_buf(),
                    "env".to_owned(),
                ))
            },
            steps: &LoadSteps {
                probe: &probe,
                gpu_available: &self.gpu,
                load: &load,
            },
        })
    }
}

pub(super) fn search_loader(host: &ModelHost<'_>) -> Result<Arc<dyn Embed>, DegradedReason> {
    host.load_for_search()
}

#[test]
fn probe_record_transitions_from_cold_to_trusted_and_stays_disabled_after_a_crash() {
    let dir = tempfile::tempdir().unwrap();
    let probe_dir = dir.path().join("probe");
    let records = ProbeRecords::new(probe_dir.clone(), "env".to_owned());
    let model = Arc::new(MockEmbedder::new());
    let loads = SharedCell::new(0);
    let probes = SharedCell::new(0);
    let host = ModelHost {
        resolve_when_needed: &|_| {
            Ok(ResolvedArtifacts {
                root: dir.path().to_owned(),
                trusted_record: None,
            })
        },
        probe_records: &|| Some(ProbeRecords::new(probe_dir.clone(), "env".to_owned())),
        steps: &LoadSteps {
            load: &|_| {
                loads.set(loads.get() + 1);
                Ok(model.clone())
            },
            probe: &|_| {
                probes.set(probes.get() + 1);
                Ok(true)
            },
            gpu_available: &|| {
                assert!(
                    fs::read_dir(&probe_dir)?
                        .flatten()
                        .any(|e| e.path().extension().is_some_and(|s| s == "running"))
                );
                Ok(true)
            },
        },
    };

    host.load_for_search().unwrap();
    host.load_for_search().unwrap();
    assert_eq!((probes.get(), loads.get(), model.calls()), (1, 2, 2));
    assert!(
        records.may_skip(),
        "a finished skipped load keeps the record"
    );

    host.load_probing().unwrap();
    assert_eq!(probes.get(), 2, "explicit validation always probes");
    assert!(records.may_skip());

    drop(records.begin_skipped_load().unwrap());
    for count in [3, 4] {
        host.load_for_search().unwrap();
        assert_eq!(probes.get(), count);
        assert!(!probe_dir.join("env.ok").exists());
    }
    ModelHost {
        probe_records: &|| None,
        ..host
    }
    .load_for_search()
    .unwrap();
    assert_eq!((probes.get(), loads.get(), model.calls()), (5, 6, 3));
}

#[test]
fn search_loader_runs_the_probe_when_the_running_marker_cannot_be_created() {
    let dir = tempfile::TempDir::new().unwrap();
    let probe_dir = dir.path().join("probe");
    let records = ProbeRecords::new(probe_dir.clone(), "env".to_owned());
    records.record_success();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir.path().join("probe"), fs::Permissions::from_mode(0o500)).unwrap();
    }
    let host = FakeHost::healthy();

    let loaded = host.serve(dir.path(), &probe_dir, search_loader);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir.path().join("probe"), fs::Permissions::from_mode(0o700)).unwrap();
    }
    assert!(loaded.is_ok(), "search must not fail or degrade");
    assert_eq!(host.probes.get(), 1);
}
