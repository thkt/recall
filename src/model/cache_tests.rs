use super::*;
use crate::test_support::{files::write as seed, test_process, wait_for};
use std::{
    io::{BufRead, BufReader, Write as _},
    net::TcpListener,
    process::{Command, Stdio},
    thread,
};

const WEIGHTS: &[u8] = b"shared weights";
const TOKENIZER: &[u8] = b"shared tokenizer";
const LEGACY: &str = ".cache/recall/models/valid";

fn spec() -> ModelSpec {
    let server =
        env::var("__MODEL_CACHE_TEST_SERVER").unwrap_or_else(|_| "http://127.0.0.1:1".into());
    ModelSpec {
        model_sha256: sha256_hex(WEIGHTS),
        tokenizer_sha256: sha256_hex(TOKENIZER),
        model_url: format!("{server}/model"),
        tokenizer_url: format!("{server}/tokenizer"),
        ..ModelSpec::default()
    }
}

fn child(root: &Path, mode: &str) -> Command {
    let mut command = test_process("model::cache::tests::cache_child");
    command.env_remove("__MODEL_CACHE_TEST_SERVER");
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

#[track_caller]
fn run(command: &mut Command) {
    assert!(command.status().unwrap().success(), "{command:?}");
}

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
    let model_file = cache.join("model.safetensors");
    let cached = || cached_artifacts(&spec, &cache);
    let assert_bad_weights = || {
        assert_eq!(
            cached().unwrap_err().to_string(),
            "model.safetensors checksum mismatch"
        )
    };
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
            assert!(!cached().unwrap());
            assert!(!cache.exists());
            seed(&model_file, b"corrupt");
            assert!(!cached().unwrap());
            fs::write(cache.join("tokenizer.json"), TOKENIZER).unwrap();
            assert_bad_weights();
            assert_eq!(fs::read(model_file).unwrap(), b"corrupt");
        }
        "reuse" => {
            assert!(cached().unwrap());
            let weights = home.join(LEGACY).join("model.safetensors");
            assert_eq!(fs::read(&weights).unwrap(), WEIGHTS);
            same_file(&model_file, &weights);
            fs::rename(&model_file, cache.join("saved-model")).unwrap();
            fs::write(&model_file, b"corrupt").unwrap();
            assert_bad_weights();
            let next = ModelSpec {
                tokenizer_sha256: sha256_hex(b"updated tokenizer"),
                ..spec.clone()
            };
            let next_cache = cache_dir(&next);
            let staging = next_cache.join(format!(".model.safetensors.{}.reuse", process::id()));
            seed(&staging, b"someone else");
            super::super::tests::assert_staging_collision(
                download_artifacts(&next, &next_cache),
                &staging,
                &next_cache.join("model.safetensors"),
            );

            for (spec, root, tokenizer_dir) in [(&spec, cache, "old"), (&next, next_cache, "new")] {
                download_artifacts(spec, &root).unwrap();
                assert!(has_artifact_pair(&root));
                assert!(cached_artifacts(spec, &root).unwrap());
                let source = home.join(format!(
                    "xdg/embedding-models/{tokenizer_dir}/tokenizer.json"
                ));
                assert_eq!(hash_file(&source).unwrap(), spec.tokenizer_sha256);
                same_file(&root.join("model.safetensors"), &weights);
                same_file(&root.join("tokenizer.json"), &source);
            }
        }
        "download" => download_artifacts(&spec, &cache).unwrap(),
        "checksum-error" => assert_eq!(
            download_artifacts(&spec, &cache).unwrap_err().to_string(),
            "download checksum mismatch"
        ),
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
    assert_eq!(
        artifact_identity(&original),
        "0477fc9ddbff8cf5374f877d4c2fa015a5d7ec4061bd615fd745e7aca40e36eb"
    );
    let mut other = original.clone();
    other.implementation = "other-implementation".into();
    other.query_prefix.push_str("different prefix");
    other.revision = "0".repeat(40);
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
        run(&mut command);
    }
}

#[test]
fn legacy_recall_cache_is_verified_and_reused_offline_without_copying() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let tokenizer = root.join("xdg/embedding-models/old");
    let corrupt = root.join(".cache/recall/models/corrupt");
    seed(
        root.join("new-hf/embedding-models/valid/model.safetensors"),
        WEIGHTS,
    );
    seed(root.join(LEGACY).join("model.safetensors"), WEIGHTS);
    seed(corrupt.join("model.safetensors"), b"invalid legacy model");
    seed(corrupt.join("tokenizer.json"), b"invalid legacy tokenizer");
    seed(tokenizer.join("tokenizer.json"), TOKENIZER);
    seed(
        root.join("xdg/embedding-models/new/tokenizer.json"),
        b"updated tokenizer",
    );
    for hf in ["new-hf", "without-home"] {
        let mut command = child(root, "reuse");
        if hf == "without-home" {
            command.env_remove("HOME");
        } else {
            command.current_dir(&tokenizer);
        }
        run(command
            .env("HF_HOME", root.join(hf))
            .env("XDG_CACHE_HOME", root.join("xdg")));
    }
    assert_eq!(
        fs::read(corrupt.join("model.safetensors")).unwrap(),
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
            ("/tokenizer", &b"wrong bytes"[..]),
            ("/model", WEIGHTS),
            ("/tokenizer", TOKENIZER),
            ("/tokenizer", &b"wrong bytes"[..]),
            ("/tokenizer", TOKENIZER),
        ] {
            let mut stream = wait_for(15, || match listener.accept() {
                Ok((stream, _)) => Some(stream),
                Err(e) if e.kind() == ErrorKind::WouldBlock => None,
                Err(e) => panic!("accepting {path}: {e}"),
            });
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
    let legacy = root.join(LEGACY);
    seed(legacy.join("model.safetensors"), WEIGHTS);
    seed(legacy.join("tokenizer.json"), TOKENIZER);
    let command = |mode| {
        let mut command = child(root, mode);
        command
            .env("HF_HOME", root.join("hf"))
            .env("RECALL_MODEL_DIR", &explicit)
            .env("__MODEL_CACHE_TEST_SERVER", &address);
        command
    };
    let partial = root.join("partial");
    run(command("checksum-error").env("RECALL_MODEL_DIR", &partial));
    assert_eq!(
        fs::read(partial.join("model.safetensors")).unwrap(),
        WEIGHTS
    );
    assert!(!partial.join("tokenizer.json").exists());
    run(&mut command("override"));
    fs::remove_file(explicit.join("tokenizer.json")).unwrap();
    run(&mut command("exit-with-lock"));
    let lock_path = explicit.join(".install.lock");
    let open_lock = || {
        fs::File::options()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap()
    };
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
    let weights = explicit.join("model.safetensors");
    let tokenizer = explicit.join("tokenizer.json");
    fs::write(&tokenizer, b"needs repair").unwrap();
    run(&mut command("checksum-error"));
    assert_eq!(fs::read(&tokenizer).unwrap(), b"needs repair");
    assert_eq!(fs::read(&weights).unwrap(), b"shared weights");
    run(&mut command("download"));
    server.join().unwrap();
    assert_eq!(fs::read(tokenizer).unwrap(), b"shared tokenizer");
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
fn stage_public_model_artifacts() {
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
