use crate::{
    embedding::{ChunkedEmbedding, EMBEDDING_DIMS, Embed, EmbedError, EmbedOptions},
    model::ModelSpec,
};
use anyhow::{Context, Result, ensure};
use llama_cpp_2::{
    context::LlamaContext,
    context::params::{LlamaAttentionType, LlamaContextParams, LlamaPoolingType},
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{LlamaModel, params::LlamaModelParams},
    token::LlamaToken,
};
#[cfg(test)]
use std::ops::Range;
use std::{
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard, OnceLock},
    thread,
};
use tokenizers::Tokenizer;

pub const MAX_TOKENS: usize = 8192;
static BACKEND: OnceLock<Result<LlamaBackend, String>> = OnceLock::new();
fn backend() -> Result<&'static LlamaBackend> {
    BACKEND
        .get_or_init(|| {
            LlamaBackend::init()
                .map(|mut b| {
                    b.void_logs();
                    b
                })
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| anyhow::anyhow!(e.clone()))
}
pub fn gpu_available() -> Result<bool> {
    Ok(backend()?.supports_gpu_offload())
}

pub fn capacity_for(tokens: usize) -> Result<u32> {
    ensure!(
        (1..=MAX_TOKENS).contains(&tokens),
        "context outside 1..8192 tokens"
    );
    Ok(u32::try_from(tokens.max(512).next_power_of_two())?)
}

type ContextSlot<'a> = Option<LlamaContext<'a>>;

self_cell::self_cell! {
    struct ModelContext {
        owner: LlamaModel,
        #[covariant]
        dependent: ContextSlot,
    }
}

pub struct Gemma {
    model: Mutex<ModelContext>,
    tokenizer: OnceLock<Result<Tokenizer, String>>,
    tokenizer_path: PathBuf,
    spec: ModelSpec,
}
struct DocumentWindow {
    tokens: Vec<LlamaToken>,
    #[cfg(test)]
    byte_range: Range<usize>,
}
impl Gemma {
    pub fn load(path: &Path, tokenizer: &Path, spec: ModelSpec) -> Result<Self> {
        let b = backend()?;
        let model = LlamaModel::load_from_file(
            b,
            path,
            &LlamaModelParams::default().with_n_gpu_layers(1000),
        )?;
        ensure!(
            model.n_embd_out() == i32::try_from(EMBEDDING_DIMS)?,
            "expected projected 768 dimensions"
        );
        Ok(Self {
            model: Mutex::new(ModelContext::new(model, |_| None)),
            tokenizer: OnceLock::new(),
            tokenizer_path: tokenizer.to_path_buf(),
            spec,
        })
    }

    fn offset_tokenizer(&self) -> Result<&Tokenizer> {
        self.tokenizer
            .get_or_init(|| Tokenizer::from_file(&self.tokenizer_path).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| anyhow::anyhow!(e.clone()))
    }

    #[allow(clippy::cast_possible_truncation)]
    fn encode(
        state: &mut ModelContext,
        inputs: &[(usize, Vec<LlamaToken>)],
        options: &EmbedOptions,
    ) -> Result<Vec<Vec<f32>>> {
        let total = inputs.iter().map(|(_, tokens)| tokens.len()).sum::<usize>();
        ensure!(
            !inputs.is_empty() && inputs.len() <= 32 && inputs.iter().all(|(_, t)| !t.is_empty()),
            "invalid embedding batch"
        );
        let capacity = capacity_for(total)?;
        let mut batch = LlamaBatch::new(total, 1);
        for (i, (_, tokens)) in inputs.iter().enumerate() {
            batch.add_sequence(tokens, i32::try_from(i)?, true)?;
        }
        let result = state.with_dependent_mut(|model, slot| -> Result<Vec<Vec<f32>>> {
            if slot.as_ref().is_none_or(|ctx| ctx.n_batch() != capacity) {
                let params = LlamaContextParams::default()
                    .with_n_ctx(NonZeroU32::new(capacity))
                    .with_n_batch(capacity)
                    .with_n_ubatch(capacity)
                    .with_n_seq_max(32)
                    .with_n_threads(4)
                    .with_n_threads_batch(4)
                    .with_embeddings(true)
                    .with_pooling_type(LlamaPoolingType::Mean)
                    .with_attention_type(LlamaAttentionType::NonCausal);
                *slot = Some(model.new_context(backend()?, params)?);
            }
            let ctx = slot.as_mut().expect("context initialized");
            if let Err(error) = ctx.encode(&mut batch) {
                *slot = None;
                return Err(error.into());
            }
            (0..inputs.len())
                .map(|i| {
                    let v = ctx.embeddings_seq_ith(i32::try_from(i)?)?;
                    ensure!(
                        v.len() == EMBEDDING_DIMS && v.iter().all(|x| x.is_finite()),
                        "invalid embedding"
                    );
                    let norm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
                    ensure!(norm > 0., "zero embedding");
                    Ok(v.iter().map(|x| (f64::from(*x) / norm) as f32).collect())
                })
                .collect()
        });
        if let Some(pause) = options.forward_pause {
            thread::sleep(pause);
        }
        result
    }

    fn locked_model(&self) -> Result<MutexGuard<'_, ModelContext>> {
        self.model
            .lock()
            .map_err(|_| anyhow::anyhow!("model lock poisoned"))
    }

    fn prefixed_tokens(model: &LlamaModel, prefix: &str, text: &str) -> Vec<LlamaToken> {
        model
            .vocab()
            .tokenize(format!("{prefix}{text}").as_bytes(), true, false)
    }

    fn query_tokens(&self, model: &LlamaModel, text: &str) -> Result<Vec<LlamaToken>> {
        let mut t = Self::prefixed_tokens(model, &self.spec.query_prefix, text);
        ensure!(!t.is_empty(), "empty token sequence");
        if t.len() > MAX_TOKENS {
            t.truncate(MAX_TOKENS);
            let eos = model.vocab().eos();
            ensure!(eos.0 >= 0, "missing EOS token");
            t[MAX_TOKENS - 1] = eos;
        }
        Ok(t)
    }

    fn document_tokens(&self, model: &LlamaModel, text: &str) -> Result<Vec<DocumentWindow>> {
        let tokenize = |s| Self::prefixed_tokens(model, &self.spec.document_prefix, s);
        let full = tokenize(text);
        if full.len() <= MAX_TOKENS {
            ensure!(!full.is_empty(), "empty token sequence");
            return Ok(vec![DocumentWindow {
                tokens: full,
                #[cfg(test)]
                byte_range: 0..text.len(),
            }]);
        }
        let raw = self
            .offset_tokenizer()?
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let offsets = raw.get_offsets();
        let count = offsets.len();
        let budget = MAX_TOKENS
            .checked_sub(tokenize("").len())
            .context("prefix exceeds token limit")?;
        ensure!(
            budget > self.spec.overlap_tokens && count > 0,
            "invalid token split budget"
        );
        let mut result = Vec::new();
        let mut start = 0;
        while start < count {
            let mut end = (start + budget).min(count);
            let lo = if start == 0 { 0 } else { offsets[start].0 };
            let window = loop {
                ensure!(end > start, "document cannot fit");
                let hi = if end == count {
                    text.len()
                } else {
                    offsets[end - 1].1
                };
                let slice = text
                    .get(lo..hi)
                    .context("tokenizer offset is not UTF-8 aligned")?;
                let t = tokenize(slice);
                if t.len() <= MAX_TOKENS {
                    break DocumentWindow {
                        tokens: t,
                        #[cfg(test)]
                        byte_range: lo..hi,
                    };
                }
                end -= 1;
            };
            result.push(window);
            if end == count {
                break;
            }
            let next = end.saturating_sub(self.spec.overlap_tokens);
            ensure!(next > start, "token splitting made no progress");
            start = next;
        }
        Ok(result)
    }
}

impl Embed for Gemma {
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let mut m = self.locked_model()?;
        let t = self.query_tokens(m.borrow_owner(), text)?;
        Ok(Self::encode(&mut m, &[(0, t)], &EmbedOptions::default())?.remove(0))
    }
    fn embed_document(&self, text: &str) -> Result<ChunkedEmbedding, EmbedError> {
        Ok(self
            .embed_documents_batch(&[text], &EmbedOptions::default())?
            .remove(0))
    }
    fn embed_documents_batch(
        &self,
        texts: &[&str],
        options: &EmbedOptions,
    ) -> Result<Vec<ChunkedEmbedding>, EmbedError> {
        let mut m = self.locked_model()?;
        let mut out = vec![Vec::new(); texts.len()];
        let budget = options
            .token_budget
            .unwrap_or(MAX_TOKENS)
            .clamp(1, MAX_TOKENS);
        let mut batch = Vec::new();
        let mut count = 0;
        let mut flush =
            |state: &mut ModelContext, batch: &mut Vec<(usize, Vec<LlamaToken>)>| -> Result<()> {
                if !batch.is_empty() {
                    let vectors = Self::encode(state, batch, options)?;
                    for ((owner, _), vector) in batch.drain(..).zip(vectors) {
                        out[owner].push(vector);
                    }
                }
                Ok(())
            };
        for (i, text) in texts.iter().enumerate() {
            for window in self.document_tokens(m.borrow_owner(), text)? {
                let tokens = window.tokens;
                if !batch.is_empty() && (batch.len() == 32 || count + tokens.len() > budget) {
                    flush(&mut m, &mut batch)?;
                    count = 0;
                }
                count += tokens.len();
                batch.push((i, tokens));
            }
        }
        flush(&mut m, &mut batch)?;
        out.into_iter().map(ChunkedEmbedding::try_new).collect()
    }
}

#[cfg(test)]
mod public_tests;
#[cfg(test)]
mod real_tests;
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn context_grows_past_initial_512_and_rejects_overflow() {
        assert_eq!(capacity_for(511).unwrap(), 512);
        assert_eq!(capacity_for(512).unwrap(), 512);
        assert_eq!(capacity_for(513).unwrap(), 1024);
        assert_eq!(capacity_for(8192).unwrap(), 8192);
        assert!(capacity_for(8193).is_err());
        assert!(capacity_for(0).is_err());
    }
}
