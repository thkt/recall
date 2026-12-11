pub const EMBEDDING_DIMS: usize = 512;

#[derive(Debug, thiserror::Error)]
pub enum EmbedError {
    #[error("text has no tokens")]
    NoTokens,
    #[error("embedding inference failed: {0}")]
    Inference(#[from] anyhow::Error),
}

pub trait Embed: Send + Sync {
    fn probe_document(&self) -> Result<(), EmbedError> {
        self.embed_documents_batch(&["probe"]).map(drop)
    }
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError>;
    fn embed_documents_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError>;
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
}
