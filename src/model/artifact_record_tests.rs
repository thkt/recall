use super::*;
use crate::commands::doctor::run_doctor_in;
use crate::commands::index::index_embedder;
use crate::commands::open_or_create_db;
use crate::commands::search::run_search_in;
use crate::commands::status::run_status_in;
use crate::embedder::MockEmbedder;
use crate::embedding::Embed;
use crate::error::RecallError;
use crate::model::tests::{FakeHost, SharedCell, search_loader};
use crate::model::{ModelHost, cache, hash_file};
use crate::test_support::{assert_healthy_chunk_result, search_command, seed_healthy_index};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

struct SyntheticModel {
    dir: tempfile::TempDir,
    root: PathBuf,
    spec: ModelSpec,
    hashes: SharedCell<usize>,
}

impl SyntheticModel {
    fn new() -> Self {
        let dir = tempfile::TempDir::new().unwrap();
        let root = dir.path().join("model");
        fs::create_dir(&root).unwrap();
        fs::write(root.join("model.gguf"), b"synthetic weights").unwrap();
        fs::write(root.join("tokenizer.json"), b"{\"synthetic\":true}").unwrap();
        let spec = ModelSpec {
            model_sha256: hash_file(&root.join("model.gguf")).unwrap(),
            tokenizer_sha256: hash_file(&root.join("tokenizer.json")).unwrap(),
            ..ModelSpec::default()
        };
        Self {
            dir,
            root,
            spec,
            hashes: SharedCell::new(0),
        }
    }

    fn records_dir(&self) -> PathBuf {
        self.dir.path().join("verified-artifacts")
    }

    fn probe_dir(&self) -> PathBuf {
        self.dir.path().join("probe")
    }

    fn resolve_with(
        &self,
        spec: &ModelSpec,
        check: ArtifactCheck,
    ) -> Result<ResolvedArtifacts, DegradedReason> {
        resolve_artifacts(check, &self.root, spec, Some(&self.records_dir()), || {
            self.hashes.set(self.hashes.get() + 1);
            cache::cached_artifacts(spec, &self.root)
        })
    }

    fn resolve(&self, check: ArtifactCheck) -> Result<ResolvedArtifacts, DegradedReason> {
        self.resolve_with(&self.spec, check)
    }

    fn serve<R>(&self, host: &FakeHost, f: impl FnOnce(&ModelHost<'_>) -> R) -> R {
        host.serve_resolving(&|check| self.resolve(check), &self.probe_dir(), f)
    }

    fn search(&self, host: &FakeHost) -> Result<Arc<dyn Embed>, DegradedReason> {
        self.serve(host, search_loader)
    }

    fn record_count(&self) -> usize {
        fs::read_dir(self.records_dir()).map_or(0, |entries| {
            entries
                .flatten()
                .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "json"))
                .count()
        })
    }

    fn record_path(&self) -> PathBuf {
        ArtifactRecord::for_model(&self.records_dir(), &self.root, &self.spec).path
    }
}

fn no_recover() -> Result<(), RecallError> {
    panic!("model recovery must not run")
}

#[test]
fn search_rechecks_only_the_missing_record() {
    let model = SyntheticModel::new();
    let host = FakeHost::healthy();
    model.search(&host).unwrap();
    assert_eq!((model.hashes.get(), host.probes.get()), (1, 1));

    fs::remove_file(model.record_path()).unwrap();
    model.search(&host).unwrap();
    assert_eq!((model.hashes.get(), host.probes.get()), (2, 1));

    fs::remove_file(model.probe_dir().join("env.ok")).unwrap();
    model.search(&host).unwrap();
    assert_eq!((model.hashes.get(), host.probes.get()), (2, 2));
}

#[test]
fn search_after_a_passed_check_returns_the_same_directory_without_hashing() {
    let model = SyntheticModel::new();

    let first = model.resolve(ArtifactCheck::TrustRecord).unwrap();
    let second = model.resolve(ArtifactCheck::TrustRecord).unwrap();

    assert_eq!(
        (
            model.hashes.get(),
            first.root,
            second.root,
            second.trusted_record.is_some()
        ),
        (1, model.root.clone(), model.root.clone(), true)
    );
}

#[test]
fn search_hashes_a_same_size_rewrite_with_its_mtime_restored_and_clears_the_record() {
    for name in ARTIFACT_NAMES {
        let model = SyntheticModel::new();
        model.resolve(ArtifactCheck::HashAndRecord).unwrap();
        let path = model.root.join(name);
        let original = fs::metadata(&path).unwrap();
        thread::sleep(Duration::from_millis(20));

        fs::write(&path, vec![b'x'; original.len().try_into().unwrap()]).unwrap();
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(original.modified().unwrap())
            .unwrap();

        let rewritten = fs::metadata(&path).unwrap();
        assert_eq!(
            (rewritten.len(), rewritten.modified().unwrap()),
            (original.len(), original.modified().unwrap()),
            "the rewrite keeps the size and mtime"
        );
        let resolved = model.resolve(ArtifactCheck::TrustRecord);
        assert_eq!(
            (resolved.err(), model.hashes.get(), model.record_count()),
            (Some(DegradedReason::ProbeFailed), 2, 0)
        );
    }
}

#[test]
fn command_loads_recheck_or_reuse_artifacts_and_probe() {
    let model = SyntheticModel::new();
    let db_path = model.dir.path().join("recall.db");
    seed_healthy_index(&open_or_create_db(&db_path).unwrap());
    let db = Some(db_path);
    let host = FakeHost::healthy();
    let counts = || {
        (
            model.hashes.get(),
            model.record_count(),
            host.probes.get(),
            host.loads.get(),
        )
    };

    let status = || {
        model
            .serve(&host, |h| run_status_in(false, &db, h))
            .unwrap()
    };
    assert_eq!(status().data["model_ready"], true);
    assert_eq!(counts(), (1, 0, 0, 0), "status before verification");

    for loads in 1..=2 {
        let out = model
            .serve(&host, |h| {
                run_search_in(search_command("healthy chunk"), &db, h)
            })
            .unwrap();
        assert_healthy_chunk_result(&out);
        assert_eq!(counts(), (2, 1, 1, loads), "search {loads}");
    }
    model.serve(&host, index_embedder).unwrap();
    assert_eq!(counts(), (3, 1, 2, 3), "index");

    let doctor = model
        .serve(&host, |h| run_doctor_in(false, false, &db, h, no_recover))
        .unwrap();
    assert_eq!(doctor.data["healthy"], true);
    assert!(!doctor.degraded);
    assert_eq!(counts(), (4, 1, 3, 4), "doctor");

    assert_eq!(status().data["model_ready"], true);
    assert_eq!(counts(), (5, 1, 3, 4), "status after verification");
}

#[test]
fn search_hashes_again_when_a_manifest_checksum_changes() {
    let changes: [fn(&mut ModelSpec); 2] = [
        |s| s.model_sha256 = "0".repeat(64),
        |s| s.tokenizer_sha256 = "0".repeat(64),
    ];
    for change in changes {
        let model = SyntheticModel::new();
        model.resolve(ArtifactCheck::HashAndRecord).unwrap();
        let mut next = model.spec.clone();
        change(&mut next);

        let resolved = model.resolve_with(&next, ArtifactCheck::TrustRecord);

        assert_eq!(
            (resolved.err(), model.hashes.get()),
            (Some(DegradedReason::ProbeFailed), 2),
            "{next:?}"
        );
    }
}

#[test]
fn search_hashes_and_loads_when_the_record_cannot_be_written_or_read() {
    let unwritable = SyntheticModel::new();
    fs::create_dir(unwritable.records_dir()).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(unwritable.records_dir(), fs::Permissions::from_mode(0o500)).unwrap();
    }
    let unreadable = SyntheticModel::new();
    fs::create_dir_all(unreadable.record_path()).unwrap();

    for model in [&unwritable, &unreadable] {
        let host = FakeHost::healthy();
        let loads: Vec<bool> = (0..2).map(|_| model.search(&host).is_ok()).collect();
        assert_eq!((loads, model.hashes.get()), (vec![true, true], 2));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(unwritable.records_dir(), fs::Permissions::from_mode(0o700)).unwrap();
    }
}

#[test]
fn failed_loads_invalidate_only_the_records_they_trusted() {
    #[derive(Debug, PartialEq, Eq)]
    enum Route {
        CachedSearch,
        SearchWithoutProbeRecord,
        ExplicitValidation,
    }
    use DegradedReason::{BackendUnavailable, ProbeFailed};
    use Route::*;
    let healthy = FakeHost::healthy();
    for route in [CachedSearch, SearchWithoutProbeRecord, ExplicitValidation] {
        for (available, load, reason, loads) in [
            (
                (|| Ok(false)) as fn() -> _,
                healthy.model,
                Some(BackendUnavailable),
                0,
            ),
            (
                || anyhow::bail!("backend check failed"),
                healthy.model,
                Some(ProbeFailed),
                0,
            ),
            (
                healthy.gpu,
                || anyhow::bail!("load failed"),
                Some(ProbeFailed),
                1,
            ),
            (
                healthy.gpu,
                || Ok(Arc::new(MockEmbedder::failing_after(0))),
                None,
                1,
            ),
        ] {
            let model = SyntheticModel::new();
            let first = FakeHost::healthy();
            model.search(&first).unwrap();
            let probe_record = model.probe_dir().join("env.ok");
            if route == SearchWithoutProbeRecord {
                fs::remove_file(&probe_record).unwrap();
            }
            let failing = FakeHost {
                probe_result: available,
                gpu: available,
                model: load,
                ..FakeHost::healthy()
            };
            let forced = route == ExplicitValidation;
            let probing = route != CachedSearch;
            let result = model.serve(&failing, |h| {
                if forced {
                    h.load_probing()
                } else {
                    h.load_for_search()
                }
            });
            // Only an isolated child has already checked the embedding in its own process.
            let expected = if probing {
                reason
            } else {
                reason.or(Some(ProbeFailed))
            };
            assert_eq!(result.err(), expected, "{route:?}");
            assert_eq!(
                (failing.probes.get(), failing.loads.get()),
                (usize::from(probing), loads),
                "{route:?}"
            );

            assert!(!probe_record.exists(), "{route:?}");
            // A fresh hash is independent of loader failure. A reused hash must be rechecked.
            assert_eq!(
                (model.hashes.get(), model.record_count()),
                (1 + usize::from(forced), usize::from(forced)),
                "{route:?}"
            );
            model.search(&first).unwrap();
            assert_eq!(
                (model.hashes.get(), first.probes.get()),
                (2, 2),
                "{route:?}"
            );
        }
    }
}

#[test]
fn replacing_either_artifact_during_hashing_withholds_the_record() {
    for name in ARTIFACT_NAMES {
        let model = SyntheticModel::new();
        let result = resolve_artifacts(
            ArtifactCheck::HashAndRecord,
            &model.root,
            &model.spec,
            Some(&model.records_dir()),
            || {
                let verified = cache::cached_artifacts(&model.spec, &model.root)?;
                let path = model.root.join(name);
                let replacement = model.root.join("replacement");
                fs::copy(&path, &replacement)?;
                fs::rename(replacement, path)?;
                Ok(verified)
            },
        );
        assert_eq!(result.unwrap().root, model.root);
        assert_eq!(model.record_count(), 0, "{name}");
        model.resolve(ArtifactCheck::TrustRecord).unwrap();
        assert_eq!((model.hashes.get(), model.record_count()), (1, 1), "{name}");
    }
}
