use std::time::Duration;

use clap::builder::TypedValueParser as _;

pub const EMBEDDING_DIMS: usize = 512;

#[derive(Debug, thiserror::Error)]
pub enum EmbedError {
    #[error("empty embedding sequence")]
    EmptySequence,
    #[error("text has no tokens")]
    NoTokens,
    #[error("embedding inference failed: {0}")]
    Inference(#[from] anyhow::Error),
}

pub struct ChunkedEmbedding(Vec<Vec<f32>>);
impl ChunkedEmbedding {
    pub fn try_new(chunks: Vec<Vec<f32>>) -> Result<Self, EmbedError> {
        if chunks.is_empty() || chunks.iter().any(Vec::is_empty) {
            return Err(EmbedError::EmptySequence);
        }
        Ok(Self(chunks))
    }
    pub fn into_chunks(self) -> Vec<Vec<f32>> {
        self.0
    }
    pub fn chunks(&self) -> &[Vec<f32>] {
        &self.0
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize, clap::Args,
)]
pub struct EmbedOptions {
    /// Forward-pass token budget override for GPU encoders; the bundled
    /// static encoder runs on the CPU and ignores it.
    #[arg(long, env = "RECALL_TOKEN_BUDGET")]
    pub token_budget: Option<usize>,

    /// Pause (in milliseconds) after each GPU forward pass for GPU encoders;
    /// the bundled static encoder runs on the CPU and ignores it.
    #[arg(value_name = "FORWARD_PAUSE_MS", long = "forward-pause-ms", env = "RECALL_FORWARD_PAUSE_MS", value_parser = clap::value_parser!(u64).map(Duration::from_millis))]
    pub forward_pause: Option<Duration>,
}

pub trait Embed: Send + Sync {
    fn probe_document(&self) -> Result<(), EmbedError> {
        self.embed_document("probe").map(drop)
    }
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError>;
    fn embed_document(&self, text: &str) -> Result<ChunkedEmbedding, EmbedError> {
        self.embed_documents_batch(&[text], &EmbedOptions::default())?
            .pop()
            .ok_or(EmbedError::EmptySequence)
    }
    fn embed_documents_batch(
        &self,
        texts: &[&str],
        options: &EmbedOptions,
    ) -> Result<Vec<ChunkedEmbedding>, EmbedError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inference_failure_preserves_the_backend_cause() {
        let cause = anyhow::anyhow!("bad weights").context("loading encoder");
        let failure = anyhow::Error::new(EmbedError::from(cause));
        let messages: Vec<_> = failure.chain().map(ToString::to_string).collect();
        assert_eq!(
            messages,
            [
                "embedding inference failed: loading encoder",
                "loading encoder",
                "bad weights"
            ]
        );
    }

    #[test]
    fn an_empty_chunk_never_becomes_a_persistable_embedding() {
        for chunks in [vec![], vec![vec![]], vec![vec![1.], vec![]]] {
            assert!(matches!(
                ChunkedEmbedding::try_new(chunks),
                Err(EmbedError::EmptySequence)
            ));
        }
    }
}
