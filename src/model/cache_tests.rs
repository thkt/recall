use super::*;
use std::{
    io::{BufRead, BufReader, Error, Write as _},
    net::TcpListener,
    process::{Command, Stdio},
    thread,
    time::Instant,
};

const WEIGHTS: &[u8] = b"shared weights";
const TOKENIZER: &[u8] = b"shared tokenizer";
const LEGACY: &str = ".cache/recall/models/valid";

fn spec() -> ModelSpec {
    let server =
        env::var("__MODEL_CACHE_TEST_SERVER").unwrap_or_else(|_| "http://127.0.0.1:1".into());
    ModelSpec {
        model_sha256: digest_hex(&Sha256::digest(WEIGHTS)),
        tokenizer_sha256: digest_hex(&Sha256::digest(TOKENIZER)),
        model_url: format!("{server}/model"),
        tokenizer_url: format!("{server}/tokenizer"),
        ..ModelSpec::default()
    }
}

fn child(root: &Path, mode: &str) -> Command {
    let mut command = Command::new(env::current_exe().unwrap());
    command.env_remove("__MODEL_CACHE_TEST_SERVER");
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

fn seed(dir: &Path, files: &[(&str, &[u8])]) {
    fs::create_dir_all(dir).unwrap();
    for (name, bytes) in files {
        fs::write(dir.join(name), bytes).unwrap();
    }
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
            fs::write(cache.join("tokenizer.json"), TOKENIZER).unwrap();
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
            let weights = home.join(LEGACY).join("model.gguf");
            assert_eq!(fs::read(&weights).unwrap(), WEIGHTS);
            #[cfg(unix)]
            same_file(&cache.join("model.gguf"), &weights);
            fs::rename(cache.join("model.gguf"), cache.join("saved-model")).unwrap();
            fs::write(cache.join("model.gguf"), b"corrupt").unwrap();
            assert_eq!(
                cached_artifacts(&spec, &cache).unwrap_err().to_string(),
                "model.gguf checksum mismatch"
            );
            let next = ModelSpec {
                tokenizer_sha256: digest_hex(&Sha256::digest(b"updated tokenizer")),
                ..spec.clone()
            };
            let next_cache = cache_dir(&next);
            fs::create_dir_all(&next_cache).unwrap();
            let staging = next_cache.join(format!(".model.gguf.{}.reuse", process::id()));
            fs::write(&staging, b"someone else").unwrap();
            let collision = download_artifacts(&next, &next_cache).unwrap_err();
            assert_eq!(
                collision.downcast_ref::<Error>().unwrap().kind(),
                ErrorKind::AlreadyExists
            );
            assert_eq!(fs::read(&staging).unwrap(), b"someone else");
            assert!(!next_cache.join("model.gguf").exists());
            fs::remove_file(staging).unwrap();

            for (spec, root, tokenizer_dir) in [(&spec, cache, "old"), (&next, next_cache, "new")] {
                download_artifacts(spec, &root).unwrap();
                assert_eq!(validate_at(&root, spec).unwrap().as_ref(), Some(&root));
                let source = home.join(format!(
                    "xdg/embedding-models/{tokenizer_dir}/tokenizer.json"
                ));
                assert_eq!(hash_file(&source).unwrap(), spec.tokenizer_sha256);
                #[cfg(unix)]
                {
                    same_file(&root.join("model.gguf"), &weights);
                    same_file(&root.join("tokenizer.json"), &source);
                }
            }
        }
        "download" | "checksum-error" => {
            let result = download_artifacts(&spec, &cache);
            if mode == "checksum-error" {
                assert_eq!(
                    result.unwrap_err().to_string(),
                    "download checksum mismatch"
                );
            } else {
                result.unwrap();
            }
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
fn cache_respects_hf_xdg_and_home_precedence() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    for (hf, xdg, home, expected) in [
        (Some("/hf"), Some("/xdg"), None, Some("/hf")),
        (Some("relative"), Some("/xdg"), None, Some("relative")),
        (Some(""), None, None, Some("")),
        (None, Some("/xdg"), None, Some("/xdg")),
        (
            None,
            Some("relative"),
            Some("/home/u"),
            Some("/home/u/.cache"),
        ),
        (None, None, Some(""), Some(".cache")),
        (None, None, None, None),
    ] {
        let mut command = child(root, "paths");
        for (name, value) in [
            ("HF_HOME", hf),
            ("XDG_CACHE_HOME", xdg),
            ("HOME", home),
            ("__MODEL_CACHE_TEST_BASE", expected),
        ] {
            if let Some(value) = value {
                command.env(name, value);
            } else {
                command.env_remove(name);
            }
        }
        assert!(command.status().unwrap().success());
    }
}

#[test]
fn legacy_recall_cache_is_verified_and_reused_offline_without_copying() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let tokenizer = root.join("xdg/embedding-models/old");
    let corrupt = root.join(".cache/recall/models/corrupt");
    seed(&root.join(LEGACY), &[("model.gguf", WEIGHTS)]);
    seed(
        &corrupt,
        &[
            ("model.gguf", b"invalid legacy model"),
            ("tokenizer.json", b"invalid legacy tokenizer"),
        ],
    );
    seed(&tokenizer, &[("tokenizer.json", TOKENIZER)]);
    seed(
        &root.join("xdg/embedding-models/new"),
        &[("tokenizer.json", b"updated tokenizer")],
    );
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
fn concurrent_downloads_share_a_lock_and_retry_only_the_damaged_artifact() {
    let dir = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        for (path, body) in [
            ("/model", WEIGHTS),
            ("/tokenizer", TOKENIZER),
            ("/tokenizer", &b"wrong bytes"[..]),
            ("/tokenizer", TOKENIZER),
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
            let mut headers = BufReader::new(&stream).lines().map(|line| line.unwrap());
            let request = headers.next().unwrap();
            assert_eq!(request.split_whitespace().nth(1), Some(path));
            assert!(
                headers.any(|line| line.is_empty()),
                "incomplete request headers"
            );
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            stream.write_all(body).unwrap();
        }
    });
    let root = dir.path();
    let explicit = root.join("explicit-recall");
    seed(
        &root.join(LEGACY),
        &[("model.gguf", WEIGHTS), ("tokenizer.json", TOKENIZER)],
    );
    let command = |mode| {
        let mut command = child(root, mode);
        command
            .env("HF_HOME", root.join("hf"))
            .env("RECALL_MODEL_DIR", &explicit)
            .env("__MODEL_CACHE_TEST_SERVER", &address);
        command
    };
    assert!(command("override").status().unwrap().success());
    fs::remove_file(explicit.join("tokenizer.json")).unwrap();
    assert!(command("exit-with-lock").status().unwrap().success());
    let lock_path = explicit.join(".install.lock");
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true);
    let open_lock = || options.open(&lock_path).unwrap();
    let lock = open_lock();
    lock.try_lock()
        .expect("exiting a process must release its lock");
    assert!(
        open_lock().try_lock().is_err(),
        "all writers must lock the same persistent file"
    );
    let children = [0, 1].map(|_| command("download").stdout(Stdio::null()).spawn().unwrap());
    lock.unlock().unwrap();
    for mut child in children {
        assert!(child.wait().unwrap().success());
    }
    let weights = explicit.join("model.gguf");
    let tokenizer = explicit.join("tokenizer.json");
    fs::write(&tokenizer, b"needs repair").unwrap();
    assert!(command("checksum-error").status().unwrap().success());
    assert_eq!(fs::read(&tokenizer).unwrap(), b"needs repair");
    assert_eq!(fs::read(&weights).unwrap(), b"shared weights");
    assert!(command("download").status().unwrap().success());
    server.join().unwrap();
    assert_eq!(fs::read(tokenizer).unwrap(), b"shared tokenizer");
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            lock.metadata().unwrap().ino(),
            fs::metadata(lock_path).unwrap().ino()
        );
        assert_eq!(lock.metadata().unwrap().mode() & 0o077, 0);
        assert_eq!(fs::metadata(weights).unwrap().mode() & 0o077, 0);
    }
}

#[test]
#[ignore = "CI staging step; downloads the pinned public pair into an explicit directory"]
fn stage_public_gemma_artifacts() {
    let spec = ModelSpec::default();
    for (_, url, _) in artifacts(&spec) {
        assert!(
            url.starts_with("https://huggingface.co/"),
            "CI accepts only public Hugging Face URLs"
        );
    }
    let root = env::var_os("RECALL_MODEL_DIR").expect("explicit CI artifact directory");
    download_artifacts(&spec, Path::new(&root)).unwrap();
}
