use super::*;
use std::{
    io::{BufRead, BufReader, Error, Write as _},
    net::TcpListener,
    process::{Command, Stdio},
    thread,
    time::Instant,
};

const UNREACHABLE_DOWNLOAD_ENDPOINT: &str = "http://127.0.0.1:1";

fn spec() -> ModelSpec {
    ModelSpec {
        model_sha256: digest_hex(&Sha256::digest(b"shared weights")),
        tokenizer_sha256: digest_hex(&Sha256::digest(b"shared tokenizer")),
        model_url: format!("{UNREACHABLE_DOWNLOAD_ENDPOINT}/model"),
        tokenizer_url: format!("{UNREACHABLE_DOWNLOAD_ENDPOINT}/tokenizer"),
        ..ModelSpec::default()
    }
}

fn child(root: &Path, mode: &str) -> Command {
    let mut command = Command::new(env::current_exe().unwrap());
    command.args(["--exact", "model::cache::tests::cache_child", "--nocapture"]);
    for key in ["HF_HOME", "XDG_CACHE_HOME", "RECALL_MODEL_DIR"] {
        command.env_remove(key);
    }
    command
        .current_dir(root)
        .env("HOME", root)
        .env("__MODEL_CACHE_TEST_ROOT", root)
        .env("__MODEL_CACHE_TEST_MODE", mode);
    command
}

#[cfg(unix)]
fn same_file(left: &Path, right: &Path) {
    use std::os::unix::fs::MetadataExt;
    let left = fs::metadata(left).unwrap();
    let right = fs::metadata(right).unwrap();
    assert_eq!((left.dev(), left.ino()), (right.dev(), right.ino()));
}

#[test]
fn cache_child() {
    let Ok(mode) = env::var("__MODEL_CACHE_TEST_MODE") else {
        return;
    };
    let home = PathBuf::from(env::var_os("__MODEL_CACHE_TEST_ROOT").unwrap());
    let spec = spec();
    let cache = cache_dir(&spec);
    match mode.as_str() {
        "paths" => {
            let expected = env::var_os("__MODEL_CACHE_TEST_BASE").map(PathBuf::from);
            for leaf in ["probe", "verified-artifacts"] {
                assert_eq!(
                    super::super::host_state_dir(leaf),
                    expected.as_ref().map(|p| p.join("recall").join(leaf))
                );
            }
            let base = expected.unwrap_or_else(|| ".cache".into());
            assert_eq!(cache.parent().unwrap(), base.join("embedding-models"));
            assert_eq!(cache.file_name().unwrap().len(), 64);
        }
        "override" => {
            assert_eq!(cache, home.join("explicit-recall"));
            assert_eq!(
                super::super::host_state_dir("probe"),
                Some(home.join("hf/recall/probe"))
            );
            assert!(cached_artifacts(&spec, &cache).unwrap().is_none());
            assert!(!cache.exists());
            fs::create_dir(&cache).unwrap();
            fs::write(cache.join("model.gguf"), b"corrupt").unwrap();
            assert_eq!(cached_artifacts(&spec, &cache).unwrap(), None);
            fs::write(cache.join("tokenizer.json"), b"shared tokenizer").unwrap();
            assert_eq!(
                cached_artifacts(&spec, &cache).unwrap_err().to_string(),
                "model.gguf checksum mismatch"
            );
            assert_eq!(fs::read(cache.join("model.gguf")).unwrap(), b"corrupt");
        }
        "reuse" => {
            assert_eq!(
                cached_artifacts(&spec, &cache).unwrap(),
                Some(cache.clone())
            );
            download_artifacts(&spec, &cache)
                .expect("download reuses verified files without a live server");
            let source = home.join(".cache/recall/models/valid");
            assert_eq!(
                fs::read(source.join("model.gguf")).unwrap(),
                b"shared weights"
            );
            #[cfg(unix)]
            {
                same_file(&source.join("model.gguf"), &cache.join("model.gguf"));
                same_file(
                    &home.join("xdg/embedding-models/old/tokenizer.json"),
                    &cache.join("tokenizer.json"),
                );
            }
            fs::rename(cache.join("model.gguf"), cache.join("saved-model")).unwrap();
            fs::write(cache.join("model.gguf"), b"corrupt").unwrap();
            assert!(
                cached_artifacts(&spec, &cache)
                    .unwrap_err()
                    .to_string()
                    .contains("checksum"),
                "a read detects a corrupt cached artifact"
            );
            download_artifacts(&spec, &cache).unwrap();
            assert_eq!(
                fs::read(cache.join("model.gguf")).unwrap(),
                b"shared weights",
                "a download repairs the corrupt artifact from the legacy bytes"
            );
        }
        "download" => {
            let address = env::var("__MODEL_CACHE_TEST_SERVER").unwrap();
            let spec = ModelSpec {
                model_url: format!("{address}/model"),
                tokenizer_url: format!("{address}/tokenizer"),
                ..spec
            };
            download_artifacts(&spec, &cache).unwrap();
        }
        "exit-with-lock" => {
            let _lock = lock_cache(&cache).unwrap();
            process::exit(0);
        }
        _ => panic!("unknown cache test mode"),
    }
}

#[test]
fn cache_key_ignores_encoder_identity_but_separates_different_artifacts() {
    let original = spec();
    let mut other = original.clone();
    other.implementation = "other-implementation".into();
    other.query_prefix.push_str("different prefix");
    other.backend_revision = "0".repeat(40);
    other.model_url.push_str("?mirror");
    assert_ne!(original.identity(), other.identity());
    assert_eq!(artifact_identity(&original), artifact_identity(&other));
    other.model_sha256 = "1".repeat(64);
    assert_ne!(artifact_identity(&original), artifact_identity(&other));
    other = original.clone();
    other.tokenizer_sha256 = "2".repeat(64);
    assert_ne!(artifact_identity(&original), artifact_identity(&other));
}

#[test]
fn cache_respects_hf_xdg_home_and_explicit_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    for (vars, expected) in [
        (
            vec![("HF_HOME", "/hf"), ("XDG_CACHE_HOME", "/xdg")],
            Some("/hf"),
        ),
        (
            vec![("HF_HOME", "relative"), ("XDG_CACHE_HOME", "/xdg")],
            Some("relative"),
        ),
        (vec![("HF_HOME", "")], Some("")),
        (vec![("XDG_CACHE_HOME", "/xdg")], Some("/xdg")),
        (
            vec![("XDG_CACHE_HOME", "relative"), ("HOME", "/home/u")],
            Some("/home/u/.cache"),
        ),
        (vec![("HOME", "")], Some(".cache")),
        (vec![], None),
    ] {
        let mut command = child(root, "paths");
        command
            .env_remove("HOME")
            .env_remove("__MODEL_CACHE_TEST_BASE")
            .envs(vars);
        if let Some(expected) = expected {
            command.env("__MODEL_CACHE_TEST_BASE", expected);
        }
        assert!(command.status().unwrap().success());
    }
    let legacy = root.join(".cache/recall/models/valid");
    fs::create_dir_all(&legacy).unwrap();
    fs::write(legacy.join("model.gguf"), b"shared weights").unwrap();
    fs::write(legacy.join("tokenizer.json"), b"shared tokenizer").unwrap();
    assert!(
        child(root, "override")
            .env("RECALL_MODEL_DIR", root.join("explicit-recall"))
            .env("HF_HOME", root.join("hf"))
            .status()
            .unwrap()
            .success()
    );
}

#[test]
fn legacy_recall_cache_is_verified_and_reused_offline_without_copying() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let valid = root.join(".cache/recall/models/valid");
    let corrupt = root.join(".cache/recall/models/corrupt");
    fs::create_dir_all(&valid).unwrap();
    fs::create_dir_all(&corrupt).unwrap();
    fs::write(valid.join("model.gguf"), b"shared weights").unwrap();
    let tokenizer = root.join("xdg/embedding-models/old");
    fs::create_dir_all(&tokenizer).unwrap();
    fs::write(tokenizer.join("tokenizer.json"), b"shared tokenizer").unwrap();
    fs::write(corrupt.join("model.gguf"), b"invalid legacy model").unwrap();
    fs::write(corrupt.join("tokenizer.json"), b"invalid legacy tokenizer").unwrap();
    for hf in ["new-hf", "without-home"] {
        let mut command = child(root, "reuse");
        if hf == "without-home" {
            command.env_remove("HOME");
        } else {
            command.current_dir(&tokenizer);
        }
        assert!(
            command
                .env("HF_HOME", root.join(hf))
                .env("XDG_CACHE_HOME", root.join("xdg"))
                .status()
                .unwrap()
                .success()
        );
    }
    assert_eq!(
        fs::read(corrupt.join("model.gguf")).unwrap(),
        b"invalid legacy model"
    );
}

#[test]
fn a_tokenizer_update_reuses_matching_files_from_separate_caches_after_a_staging_collision() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("shared");
    let weights = dir.path().join("old-recall");
    let tokenizer = dir.path().join("new-tokenizer");
    let corrupt = dir.path().join("invalid");
    for path in [&root, &weights, &tokenizer, &corrupt] {
        fs::create_dir_all(path).unwrap();
    }
    fs::write(weights.join("model.gguf"), b"shared weights").unwrap();
    fs::write(weights.join("tokenizer.json"), b"shared tokenizer").unwrap();
    fs::write(tokenizer.join("tokenizer.json"), b"updated tokenizer").unwrap();
    let next = ModelSpec {
        tokenizer_sha256: digest_hex(&Sha256::digest(b"updated tokenizer")),
        ..spec()
    };
    fs::write(corrupt.join("model.gguf"), b"invalid").unwrap();
    let legacy = [corrupt, weights, tokenizer];
    let temp = root.join(format!(".model.gguf.{}.reuse", process::id()));
    fs::write(&temp, b"someone else").unwrap();
    let collision = download_artifacts_at(&root, &next, &legacy).unwrap_err();
    assert_eq!(
        collision.downcast_ref::<Error>().unwrap().kind(),
        ErrorKind::AlreadyExists
    );
    assert_eq!(fs::read(&temp).unwrap(), b"someone else");
    assert!(!root.join("model.gguf").exists());
    fs::remove_file(temp).unwrap();

    download_artifacts_at(&root, &next, &legacy).unwrap();
    assert_eq!(validate_at(&root, &next).unwrap(), Some(root.clone()));
    #[cfg(unix)]
    {
        same_file(&root.join("model.gguf"), &legacy[1].join("model.gguf"));
        same_file(
            &root.join("tokenizer.json"),
            &legacy[2].join("tokenizer.json"),
        );
    }
}

#[test]
fn concurrent_downloads_fetch_each_artifact_only_once() {
    let dir = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        for (path, body) in [
            ("/model", &b"shared weights"[..]),
            ("/tokenizer", &b"shared tokenizer"[..]),
        ] {
            let deadline = Instant::now() + Duration::from_secs(15);
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error) if error.kind() == ErrorKind::WouldBlock => {
                        assert!(Instant::now() < deadline, "missing request {path}");
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(error) => panic!("{error}"),
                }
            };
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut request = BufReader::new(&stream);
            let mut line = String::new();
            request.read_line(&mut line).unwrap();
            assert_eq!(line.split_whitespace().nth(1), Some(path));
            loop {
                line.clear();
                request.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
            }
            drop(request);
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            stream.write_all(body).unwrap();
        }
    });
    let mut children = Vec::new();
    for _ in 0..2 {
        children.push(
            child(dir.path(), "download")
                .env("__MODEL_CACHE_TEST_SERVER", &address)
                .stdout(Stdio::null())
                .spawn()
                .unwrap(),
        );
    }
    for mut child in children {
        assert!(child.wait().unwrap().success());
    }
    server.join().unwrap();
}

#[test]
fn cache_lock_survives_process_exit_without_stale_locking() {
    let dir = tempfile::tempdir().unwrap();
    assert!(
        child(dir.path(), "exit-with-lock")
            .status()
            .unwrap()
            .success()
    );
    let base = dir.path().join(".cache/embedding-models");
    let root = fs::read_dir(base).unwrap().next().unwrap().unwrap().path();
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(root.join(".install.lock"))
        .unwrap();
    lock.try_lock()
        .expect("exiting a process must release its lock");
    let second = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(root.join(".install.lock"))
        .unwrap();
    assert!(
        second.try_lock().is_err(),
        "all writers must lock the same persistent file"
    );
}
