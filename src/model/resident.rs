use super::{
    ModelHost,
    artifact_record::current_identities,
    cache_dir,
    probe_record::Snapshot,
    record::{host_state_dir, record_key},
    selected,
};
use crate::embedding::{ChunkedEmbedding, Embed, EmbedError, EmbedOptions};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    borrow::Cow,
    fs::{self, DirBuilder, File},
    io::{self, BufReader, BufWriter, Write},
    net::Shutdown,
    os::unix::{
        fs::{DirBuilderExt, MetadataExt, PermissionsExt},
        net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Serialize, Deserialize)]
enum Request<'a> {
    Ready,
    Query(Cow<'a, str>),
    Documents(Vec<Cow<'a, str>>, EmbedOptions),
}

type Reply = Result<Vec<Vec<Vec<f32>>>, String>;

struct Resident(PathBuf);

fn socket_path(dir: &Path) -> Result<PathBuf> {
    let root = cache_dir().canonicalize()?;
    let files = current_identities(&root).context("missing model artifacts")?;
    let snapshot = Snapshot::host(&selected().identity())?;
    let key = record_key([
        snapshot.key().as_bytes(),
        root.as_os_str().as_encoded_bytes(),
        &serde_json::to_vec(&files)?,
    ]);
    Ok(dir.join(format!("{}.sock", &key[..24])))
}

fn private_directory(dir: &Path) -> bool {
    fs::symlink_metadata(dir).is_ok_and(|meta| {
        // SAFETY: geteuid takes no arguments and cannot fail.
        #[allow(unsafe_code)]
        let uid = unsafe { libc::geteuid() };
        meta.is_dir() && meta.uid() == uid && meta.permissions().mode() & 0o077 == 0
    })
}

pub(crate) fn connect() -> Option<Arc<dyn Embed>> {
    let dir = host_state_dir("resident")?;
    if !private_directory(&dir) {
        return None;
    }
    let model = Resident(socket_path(&dir).ok()?);
    model.call(&Request::Ready).ok()?;
    tracing::info!("using resident embedding model");
    Some(Arc::new(model))
}

impl Resident {
    fn call(&self, request: &Request) -> Result<Vec<Vec<Vec<f32>>>> {
        let stream = UnixStream::connect(&self.0)?;
        let mut writer = BufWriter::new(&stream);
        serde_json::to_writer(&mut writer, request)?;
        writer.flush()?;
        stream.shutdown(Shutdown::Write)?;
        let reply: Reply = serde_json::from_reader(BufReader::new(&stream))?;
        reply.map_err(anyhow::Error::msg)
    }
}

impl Embed for Resident {
    fn probe_document(&self) -> Result<(), EmbedError> {
        // The Ready reply is sent only after the resident model passes the document probe.
        Ok(())
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        self.call(&Request::Query(text.into()))?
            .pop()
            .and_then(|mut windows| windows.pop())
            .ok_or(EmbedError::EmptySequence)
    }

    fn embed_document(&self, text: &str) -> Result<ChunkedEmbedding, EmbedError> {
        self.embed_documents_batch(&[text], &EmbedOptions::default())?
            .pop()
            .ok_or(EmbedError::EmptySequence)
    }

    fn embed_documents_batch(
        &self,
        texts: &[&str],
        options: &EmbedOptions,
    ) -> Result<Vec<ChunkedEmbedding>, EmbedError> {
        let docs = self.call(&Request::Documents(
            texts.iter().map(|&text| text.into()).collect(),
            *options,
        ))?;
        docs.into_iter().map(ChunkedEmbedding::try_new).collect()
    }
}

pub(crate) fn serve(host: &ModelHost<'_>) -> Result<()> {
    let dir = host_state_dir("resident").context("model cache directory unavailable")?;
    DirBuilder::new().recursive(true).mode(0o700).create(&dir)?;
    ensure!(
        private_directory(&dir),
        "resident directory must be private: {}",
        dir.display()
    );
    let path = socket_path(&dir)?;
    let lock = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path.with_extension("lock"))?;
    lock.try_lock().context("another model server is running")?;
    let model = host.load_cached().map_err(|e| anyhow::anyhow!("{e}"))?;
    model.probe_document()?;
    ensure!(
        socket_path(&dir)? == path,
        "model artifacts changed during startup"
    );
    match fs::remove_file(&path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    let listener = UnixListener::bind(path)?;
    eprintln!("Model ready for recall index. Press Ctrl-C to stop.");
    for stream in listener.incoming() {
        let stream = stream?;
        let result = (|| -> Result<_> {
            Ok(match serde_json::from_reader(BufReader::new(&stream))? {
                Request::Ready => Vec::new(),
                Request::Query(text) => vec![vec![model.embed_query(&text)?]],
                Request::Documents(docs, options) => {
                    let texts = docs.iter().map(AsRef::as_ref).collect::<Vec<_>>();
                    model
                        .embed_documents_batch(&texts, &options)?
                        .into_iter()
                        .map(ChunkedEmbedding::into_chunks)
                        .collect()
                }
            })
        })();
        let reply: Reply = result.map_err(|e| e.to_string());
        let mut writer = BufWriter::new(stream);
        if let Err(e) = serde_json::to_writer(&mut writer, &reply)
            .map_err(io::Error::other)
            .and_then(|()| writer.flush())
        {
            tracing::debug!(%e, "model client disconnected");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{embedder::MockEmbedder, model::tests::FakeHost};
    use std::{
        env,
        process::Command,
        thread,
        time::{Duration, Instant},
    };

    #[test]
    fn resident_serves_embeddings_over_a_private_socket() {
        // Isolate the cache environment and the long-lived server in a test subprocess.
        if env::var_os("__RECALL_RESIDENT_TEST").is_none() {
            let dir = tempfile::tempdir_in("/tmp").unwrap();
            fs::write(dir.path().join("model.gguf"), b"test weights").unwrap();
            fs::write(dir.path().join("tokenizer.json"), b"{}").unwrap();
            let status = Command::new(env::current_exe().unwrap())
                .args([
                    "--exact",
                    "model::resident::tests::resident_serves_embeddings_over_a_private_socket",
                    "--nocapture",
                ])
                .env("__RECALL_RESIDENT_TEST", "1")
                .env("HF_HOME", dir.path())
                .env("RECALL_MODEL_DIR", dir.path())
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let root = cache_dir();
        assert!(connect().is_none());
        let server = thread::spawn(move || {
            let host = FakeHost {
                model: || Ok(Arc::new(MockEmbedder::failing_on_text("bad input"))),
                ..FakeHost::healthy()
            };
            host.serve(&root, &root.join("records"), serve).unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(10);
        let client = loop {
            if let Some(client) = connect() {
                break client;
            }
            assert!(
                !server.is_finished() && Instant::now() < deadline,
                "resident server did not start"
            );
            thread::sleep(Duration::from_millis(10));
        };

        let expected = MockEmbedder::new();
        client.probe_document().unwrap();
        assert_eq!(
            client.embed_query("query").unwrap(),
            expected.embed_query("query").unwrap()
        );
        assert_eq!(
            client.embed_document("one").unwrap().chunks(),
            expected.embed_document("one").unwrap().chunks()
        );
        let options = EmbedOptions {
            token_budget: Some(512),
            forward_pause: Some(Duration::from_millis(1)),
        };
        assert!(
            client
                .embed_documents_batch(&["bad input"], &options)
                .err()
                .expect("resident must return the inference error")
                .to_string()
                .contains("bad input")
        );
        let documents = client
            .embed_documents_batch(&["first", "second"], &options)
            .unwrap();
        assert_eq!(documents.len(), 2);
        for (document, text) in documents.iter().zip(["first", "second"]) {
            assert_eq!(
                document.chunks(),
                expected.embed_document(text).unwrap().chunks()
            );
        }
    }
}
