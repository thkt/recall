use super::*;
use crate::commands::open_or_create_db;
use crate::embedding::Embed;
use crate::model::{ModelHost, cache, sha256_hex, tests::FakeHost};
use crate::test_support::{
    expected_s1, failing_model, files::write, permissions::temporary_mode, rewrite_with_mtime,
    seed_healthy_index,
};
use crate::{dispatch, parse_cli};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::thread;
use std::time::Duration;

struct SyntheticModel {
    dir: tempfile::TempDir,
    root: PathBuf,
    spec: ModelSpec,
    records: PathBuf,
    hashes: AtomicUsize,
}

impl SyntheticModel {
    fn new() -> Self {
        let dir = tempfile::TempDir::new().unwrap();
        let root = dir.path().join("model");
        let model = b"synthetic weights";
        let tokenizer = br#"{"synthetic":true}"#;
        write(root.join("model.safetensors"), model);
        write(root.join("tokenizer.json"), tokenizer);
        let spec = ModelSpec {
            model_sha256: sha256_hex(model),
            tokenizer_sha256: sha256_hex(tokenizer),
            ..ModelSpec::default()
        };
        Self {
            records: dir.path().join("verified-artifacts"),
            dir,
            root,
            spec,
            hashes: AtomicUsize::new(0),
        }
    }

    fn resolve(&self, check: ArtifactCheck) -> Result<ResolvedArtifacts, DegradedReason> {
        resolve_artifacts(
            check,
            &self.root,
            &self.spec,
            Some(&self.records),
            |root, spec| {
                self.hashes.fetch_add(1, Relaxed);
                cache::cached_artifacts(spec, root)
            },
        )
    }

    fn serve<R>(&self, host: &FakeHost, f: impl FnOnce(&ModelHost<'_>) -> R) -> R {
        host.serve_resolving(&|check| self.resolve(check), f)
    }

    fn load_cached(&self, host: &FakeHost) {
        self.serve(host, |model| {
            model.load_cached().unwrap();
        });
    }

    fn record_count(&self) -> usize {
        super::super::record::allow_missing(fs::read_dir(&self.records))
            .unwrap()
            .into_iter()
            .flatten()
            .inspect(|entry| assert_eq!(entry.as_ref().unwrap().path(), self.record_path()))
            .count()
    }

    fn record_path(&self) -> PathBuf {
        ArtifactRecord::for_model(&self.records, &self.root, &self.spec).0
    }
}

#[test]
fn search_rechecks_only_the_missing_record() {
    let model = SyntheticModel::new();
    let host = FakeHost::healthy();
    assert_eq!(
        model.resolve(ArtifactCheck::TrustRecord).unwrap().root,
        model.root
    );
    model.load_cached(&host);
    assert_eq!(
        (model.hashes.load(Relaxed), host.loads.load(Relaxed)),
        (1, 1)
    );

    let reused = model.resolve(ArtifactCheck::TrustRecord).unwrap();
    assert_eq!(reused.root, model.root);
    assert!(reused.trusted_record.is_some());
    let mut expected = (1, 1);
    for forget_hash in [true, false, true] {
        if forget_hash {
            fs::remove_file(model.record_path()).unwrap();
            expected.0 += 1;
        }
        expected.1 += 1;
        model.load_cached(&host);
        assert_eq!(
            (model.hashes.load(Relaxed), host.loads.load(Relaxed)),
            expected
        );
    }
}

#[test]
fn changing_either_checksum_or_rewriting_its_file_forces_a_hash() {
    for name in ARTIFACT_NAMES {
        let mut model = SyntheticModel::new();
        model.resolve(ArtifactCheck::HashAndRecord).unwrap();
        let original = model.spec.clone();
        let checksum = if name == "model.safetensors" {
            &mut model.spec.model_sha256
        } else {
            &mut model.spec.tokenizer_sha256
        };
        *checksum = "0".repeat(64);
        let check = ArtifactCheck::TrustRecord;
        assert_eq!(
            model.resolve(check).err(),
            Some(DegradedReason::ProbeFailed)
        );
        model.spec = original;
        assert_eq!((model.hashes.load(Relaxed), model.record_count()), (2, 1));
        assert!(model.resolve(check).unwrap().trusted_record.is_some());
        assert_eq!(model.hashes.load(Relaxed), 2);

        let path = model.root.join(name);
        let original = fs::metadata(&path).unwrap();
        thread::sleep(Duration::from_millis(20));
        rewrite_with_mtime(
            &path,
            vec![b'x'; original.len().try_into().unwrap()],
            original.modified().unwrap(),
        );
        let rewritten = fs::metadata(&path).unwrap();
        assert_eq!(
            (rewritten.len(), rewritten.modified().unwrap()),
            (original.len(), original.modified().unwrap())
        );
        assert_eq!(
            model.resolve(check).err(),
            Some(DegradedReason::ProbeFailed)
        );
        assert_eq!((model.hashes.load(Relaxed), model.record_count()), (3, 0));
    }
}

#[test]
fn command_loads_recheck_or_reuse_artifacts() {
    let model = SyntheticModel::new();
    let db_path = model.dir.path().join("recall.db");
    seed_healthy_index(&open_or_create_db(&db_path).unwrap());
    let host = FakeHost::healthy();
    let counts = || {
        (
            model.hashes.load(Relaxed),
            model.record_count(),
            host.loads.load(Relaxed),
        )
    };

    let call = |args: &[&str]| {
        let mut cli = parse_cli(args.iter().map(Into::into).collect()).unwrap();
        cli.db_path = Some(db_path.clone());
        model.serve(&host, |h| dispatch(cli, h)).unwrap()
    };
    let status = || call(&["recall", "status"]);
    assert_eq!(status().json()["model_ready"], true);
    assert_eq!(counts(), (1, 0, 0), "status before verification");

    for loads in 1..=2 {
        model.load_cached(&host);
        assert_eq!(counts(), (2, 1, loads), "index {loads}");
    }
    let out = call(&["recall", "search", "healthy chunk"]);
    let data = expected_s1("healthy chunk", Some(1));
    out.assert_clean_output(&data);
    assert_eq!(counts(), (2, 1, 3), "search after index");

    let doctor = call(&["recall", "doctor"]);
    assert_eq!(doctor.json()["healthy"], true);
    assert!(!doctor.degraded);
    assert_eq!(counts(), (3, 1, 4), "doctor");

    assert_eq!(status().json()["model_ready"], true);
    assert_eq!(counts(), (4, 1, 4), "status after verification");
}

#[test]
fn search_hashes_and_loads_when_the_record_cannot_be_written_or_read() {
    for record_state in ["unwritable", "directory", "invalid json", "extra field"] {
        let model = SyntheticModel::new();
        fs::create_dir(&model.records).unwrap();
        let record = model.record_path();
        let _restore =
            (record_state == "unwritable").then(|| temporary_mode(&model.records, 0o500));
        let repairable = match record_state {
            "unwritable" => false,
            "directory" => {
                fs::create_dir(&record).unwrap();
                false
            }
            state => {
                let files = current_identities(&model.root).unwrap();
                let extra = serde_json::json!({"artifacts": files, "extra": true}).to_string();
                fs::write(&record, if state == "invalid json" { "{" } else { &extra }).unwrap();
                true
            }
        };
        let host = FakeHost::healthy();
        for _ in 0..2 {
            model.load_cached(&host);
        }
        assert_eq!(
            model.hashes.load(Relaxed),
            if repairable { 1 } else { 2 },
            "{record_state}"
        );
    }
}

#[test]
fn failed_loads_invalidate_only_the_records_they_trusted() {
    use ArtifactCheck::{HashAndRecord, TrustRecord};
    let bad_load: fn() -> anyhow::Result<Arc<dyn Embed>> = || anyhow::bail!("load failed");
    let bad_embedding: fn() -> anyhow::Result<Arc<dyn Embed>> = || Ok(failing_model());
    for check in [TrustRecord, HashAndRecord] {
        let forced = check == HashAndRecord;
        for (load, expected) in [
            (bad_load, Some(DegradedReason::ProbeFailed)),
            (bad_embedding, None),
        ] {
            let model = SyntheticModel::new();
            let first = FakeHost::healthy();
            model.load_cached(&first);
            let failing = FakeHost {
                model: load,
                ..FakeHost::healthy()
            };
            let result = model.serve(&failing, |h| h.load(check));
            assert_eq!(result.err(), expected, "{check:?}");
            assert_eq!(failing.loads.load(Relaxed), 1, "{check:?}");
            let new_hash = usize::from(forced);
            assert_eq!(
                (model.hashes.load(Relaxed), model.record_count()),
                (1 + new_hash, new_hash),
                "{check:?}"
            );
            model.load_cached(&first);
            assert_eq!(model.hashes.load(Relaxed), 2, "{check:?}");
            assert_eq!(model.record_count(), 1, "{check:?}");
        }
    }
}

#[test]
fn replacing_either_artifact_during_hashing_withholds_the_record() {
    for name in ARTIFACT_NAMES {
        let model = SyntheticModel::new();
        for existing in [false, true] {
            let before = fs::read(model.record_path()).ok();
            assert_eq!(before.is_some(), existing);
            let result = resolve_artifacts(
                ArtifactCheck::HashAndRecord,
                &model.root,
                &model.spec,
                Some(&model.records),
                |root, spec| {
                    let verified = cache::cached_artifacts(spec, root)?;
                    let path = root.join(name);
                    let replacement = root.join("replacement");
                    fs::copy(&path, &replacement)?;
                    fs::rename(replacement, path)?;
                    Ok(verified)
                },
            );
            assert_eq!(result.unwrap().root, model.root);
            assert_eq!(fs::read(model.record_path()).ok(), before, "{name}");
            assert_eq!(model.record_count(), usize::from(existing));
            model.resolve(ArtifactCheck::TrustRecord).unwrap();
            assert_eq!(
                (model.hashes.load(Relaxed), model.record_count()),
                (1 + usize::from(existing), 1),
                "{name}"
            );
        }
    }
}
