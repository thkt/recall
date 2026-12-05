#![cfg(test)]
use super::*;
use crate::db::setup_test_db;
use crate::embedder::MockEmbedder;
use crate::error::{RecallError, error_envelope};
use crate::test_support::TestSql as _;
use crate::test_support::permissions::temporary_mode;
use crate::test_support::seed_healthy_index;
use crossbeam_utils::atomic::AtomicCell;
use std::os::unix::fs::MetadataExt;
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
        "afe108ce94dee1c05a7a103feb956e82f4fb48b7085241d56d29c6322cf0d380"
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
pub(super) fn assert_staging_collision(result: Result<()>, temp: &Path, dest: &Path) {
    let error = result.unwrap_err();
    assert_eq!(
        error.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(fs::read(temp).unwrap(), b"someone else");
    assert!(!dest.exists());
    fs::remove_file(temp).unwrap();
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
    let digest = sha256_hex(bytes);
    let install =
        |stream: &mut dyn Read| install_artifact(dir.path(), "model.gguf", &digest, stream);
    let temp = dir
        .path()
        .join(format!(".model.gguf.{}.download", process::id()));
    fs::write(&temp, b"someone else").unwrap();
    assert_staging_collision(install(&mut bytes.as_slice()), &temp, &dest);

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
    assert_eq!(fs::metadata(&dest).unwrap().mode() & 0o077, 0);
    assert_eq!(fs::read(dest).unwrap(), bytes);
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}
#[test]
fn binding_an_index_whose_identity_cannot_be_read_exits_as_an_io_failure() {
    let mut c = Connection::open_in_memory().unwrap();
    c.batch("CREATE TABLE embedding_identity(singleton INTEGER PRIMARY KEY, manifest TEXT)");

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
        c.scalar::<Vec<u8>>(
            "SELECT embedding FROM vec_chunks WHERE chunk_id=1 AND sub_idx=0",
            [],
        )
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
        check_index(&saved, &old.identity()).unwrap();
        bind_index(&mut saved, &old).unwrap();
        assert_eq!(saved_bytes(&saved), original);

        let mut new = Connection::open_in_memory().unwrap();
        bind_index(&mut new, &next).unwrap();
        check_index(&new, &next.identity()).unwrap();
        assert!(matches!(
            check_index(&new, &old.identity()),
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

pub(crate) struct FakeHost {
    pub(crate) artifacts: AtomicCell<Result<(), DegradedReason>>,
    pub(crate) probe_result: fn() -> Result<bool>,
    pub(crate) gpu: fn() -> Result<bool>,
    pub(crate) model: fn() -> Result<Arc<dyn Embed>>,
    pub(crate) probes: AtomicCell<usize>,
    pub(crate) loads: AtomicCell<usize>,
}

impl FakeHost {
    pub(crate) fn healthy() -> Self {
        Self {
            artifacts: AtomicCell::new(Ok(())),
            probe_result: || Ok(true),
            gpu: || Ok(true),
            model: || Ok(Arc::new(MockEmbedder::new())),
            probes: AtomicCell::new(0),
            loads: AtomicCell::new(0),
        }
    }

    pub(crate) fn not_installed() -> Self {
        Self {
            artifacts: AtomicCell::new(Err(DegradedReason::NotInstalled)),
            ..Self::healthy()
        }
    }

    pub(crate) fn install_if(&self, expected: bool) -> Result<(), RecallError> {
        assert!(expected, "unexpected model recovery");
        self.artifacts.store(Ok(()));
        Ok(())
    }

    pub(crate) fn serve<R>(
        &self,
        root: &Path,
        records_dir: &Path,
        f: impl FnOnce(&ModelHost<'_>) -> R,
    ) -> R {
        let resolve = |_: ArtifactCheck| {
            self.artifacts.load().map(|()| ResolvedArtifacts {
                root: root.to_owned(),
                trusted_record: None,
            })
        };
        self.serve_resolving(&resolve, records_dir, f)
    }

    pub(crate) fn serve_resolving<R>(
        &self,
        resolve: ResolveArtifacts<'_>,
        records_dir: &Path,
        f: impl FnOnce(&ModelHost<'_>) -> R,
    ) -> R {
        f(&ModelHost {
            resolve_when_needed: resolve,
            probe_records: &|| Some(ProbeRecords::new(records_dir, "env")),
            probe: &|_| {
                self.probes.fetch_add(1);
                (self.probe_result)()
            },
            gpu_available: &self.gpu,
            open_model: &|_| {
                self.loads.fetch_add(1);
                (self.model)()
            },
        })
    }
}

pub(crate) fn no_recover() -> Result<(), RecallError> {
    panic!("model recovery must not run")
}

#[test]
fn probe_record_transitions_from_cold_to_trusted_and_stays_disabled_after_a_crash() {
    let dir = tempfile::tempdir().unwrap();
    let probe_dir = dir.path().join("probe");
    let records = ProbeRecords::new(&probe_dir, "env");
    let model = Arc::new(MockEmbedder::new());
    let loads = AtomicCell::new(0_usize);
    let fixture = FakeHost::healthy();
    fixture.serve(dir.path(), &probe_dir, |base| {
        let host = ModelHost {
            open_model: &|_| {
                loads.fetch_add(1);
                Ok(model.clone())
            },
            gpu_available: &|| {
                assert!(
                    fs::read_dir(&probe_dir)?
                        .flatten()
                        .any(|e| e.path().extension().is_some_and(|s| s == "running"))
                );
                Ok(true)
            },
            ..*base
        };

        host.load_cached().unwrap();
        host.load_cached().unwrap();
        assert_eq!(
            (fixture.probes.load(), loads.load(), model.calls()),
            (1, 2, 2)
        );
        assert!(
            records.may_skip(),
            "a finished skipped load keeps the record"
        );

        {
            let _restore = temporary_mode(&probe_dir, 0o500);
            host.load_cached()
                .expect("an unwritable marker must fall back to a real probe");
            assert_eq!(fixture.probes.load(), 2);
        }
        host.load_probing().unwrap();
        assert_eq!(
            fixture.probes.load(),
            3,
            "explicit validation always probes"
        );
        assert!(records.may_skip());

        records.leave_unlocked_marker();
        for count in [4, 5] {
            host.load_cached().unwrap();
            assert_eq!(fixture.probes.load(), count);
            assert!(!probe_dir.join("env.ok").exists());
        }
        ModelHost {
            probe_records: &|| None,
            ..host
        }
        .load_cached()
        .unwrap();
        assert_eq!(
            (fixture.probes.load(), loads.load(), model.calls()),
            (6, 7, 4)
        );
    });
}
