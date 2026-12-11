use crate::embedding::{ChunkedEmbedding, EMBEDDING_DIMS, Embed, EmbedError, EmbedOptions};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    fs::File,
    io::{self, BufReader, Read},
    num::NonZeroUsize,
    panic,
    path::Path,
    thread,
};
use tokenizers::Tokenizer;

const WEIGHTS_TENSOR: &str = "embedding.weight";
const UNKNOWN_TOKEN: &str = "[UNK]";

#[derive(Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

pub struct StaticEmbedding {
    rows: Vec<u16>,
    vocab: usize,
    halves: Vec<f32>,
    unknown: u32,
    tokenizer: Tokenizer,
    query_prefix: String,
    document_prefix: String,
}

fn f16_to_f32(bits: u16) -> f32 {
    let negative = bits >> 15 == 1;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let fraction = u32::from(bits & 0x3ff);
    let magnitude = match exponent {
        0 => f32::from(bits & 0x3ff) * f32::from_bits(0x3380_0000),
        0x1f => f32::from_bits((0xff << 23) | (fraction << 13)),
        _ => f32::from_bits(((exponent + 112) << 23) | (fraction << 13)),
    };
    if negative { -magnitude } else { magnitude }
}

fn read_rows(path: &Path) -> Result<(Vec<u16>, usize)> {
    let mut file = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut length = [0; 8];
    file.read_exact(&mut length)?;
    let header_len = usize::try_from(u64::from_le_bytes(length))?;
    ensure!(
        header_len <= 1 << 24,
        "safetensors header is too large: {header_len} bytes"
    );
    let mut header = vec![0; header_len];
    file.read_exact(&mut header)?;
    let mut header: serde_json::Value = serde_json::from_slice(&header)?;
    let info: TensorInfo = serde_json::from_value(
        header
            .get_mut(WEIGHTS_TENSOR)
            .map(serde_json::Value::take)
            .with_context(|| format!("safetensors file has no {WEIGHTS_TENSOR}"))?,
    )?;
    let [vocab, width] = info.shape[..] else {
        anyhow::bail!("{WEIGHTS_TENSOR} must be a matrix, not {:?}", info.shape);
    };
    ensure!(
        info.dtype == "F16" && width >= EMBEDDING_DIMS && vocab > 0,
        "{WEIGHTS_TENSOR} must be F16 with at least {EMBEDDING_DIMS} columns, not {} {:?}",
        info.dtype,
        info.shape
    );
    let [start, end] = info.data_offsets;
    ensure!(
        end.checked_sub(start) == u64::try_from(vocab * width * 2).ok(),
        "{WEIGHTS_TENSOR} offsets do not match its shape"
    );
    io::copy(&mut (&mut file).take(start), &mut io::sink())?;
    let mut row = vec![0; width * 2];
    let mut rows = Vec::with_capacity(vocab * EMBEDDING_DIMS);
    for _ in 0..vocab {
        file.read_exact(&mut row)?;
        let (halves, _) = row[..EMBEDDING_DIMS * 2].as_chunks::<2>();
        rows.extend(halves.iter().map(|&bytes| u16::from_le_bytes(bytes)));
    }
    Ok((rows, vocab))
}

impl StaticEmbedding {
    pub fn load(
        weights: &Path,
        tokenizer: &Path,
        query_prefix: &str,
        document_prefix: &str,
    ) -> Result<Self> {
        let (rows, vocab) = read_rows(weights)?;
        let mut tokenizer = Tokenizer::from_file(tokenizer).map_err(anyhow::Error::from_boxed)?;
        tokenizer.with_padding(None);
        let unknown = tokenizer
            .token_to_id(UNKNOWN_TOKEN)
            .with_context(|| format!("tokenizer has no {UNKNOWN_TOKEN} token"))?;
        ensure!(
            usize::try_from(unknown)? < vocab,
            "{UNKNOWN_TOKEN} is outside the weights"
        );
        Ok(Self {
            rows,
            vocab,
            halves: (0..=u16::MAX).map(f16_to_f32).collect(),
            unknown,
            tokenizer,
            query_prefix: query_prefix.to_owned(),
            document_prefix: document_prefix.to_owned(),
        })
    }

    fn token_ids(&self, prefix: &str, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .tokenizer
            .encode(format!("{prefix}{text}"), false)
            .map_err(anyhow::Error::from_boxed)?;
        Ok(encoding.get_ids().to_vec())
    }

    fn pool(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut sum = vec![0.0_f32; EMBEDDING_DIMS];
        for &id in ids {
            let id = usize::try_from(id)?;
            ensure!(id < self.vocab, "token id {id} is outside the weights");
            let row = &self.rows[id * EMBEDDING_DIMS..(id + 1) * EMBEDDING_DIMS];
            for (total, &half) in sum.iter_mut().zip(row) {
                *total += self.halves[usize::from(half)];
            }
        }
        let norm = sum.iter().map(|x| x * x).sum::<f32>().sqrt();
        ensure!(norm.is_normal(), "embedding has no direction");
        Ok(sum.into_iter().map(|x| x / norm).collect())
    }

    fn embed_one_document(&self, text: &str) -> Result<Vec<f32>> {
        let ids = self.token_ids(&self.document_prefix, text)?;
        if ids.is_empty() {
            return self.pool(&[self.unknown]);
        }
        self.pool(&ids)
    }
}

impl Embed for StaticEmbedding {
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let ids = self.token_ids(&self.query_prefix, text)?;
        if ids.is_empty() {
            return Err(EmbedError::NoTokens);
        }
        Ok(self.pool(&ids)?)
    }

    fn embed_documents_batch(
        &self,
        texts: &[&str],
        _: &EmbedOptions,
    ) -> Result<Vec<ChunkedEmbedding>, EmbedError> {
        let threads = thread::available_parallelism().map_or(1, NonZeroUsize::get);
        let per_thread = texts.len().div_ceil(threads).max(1);
        let parts = thread::scope(|scope| {
            let workers: Vec<_> = texts
                .chunks(per_thread)
                .map(|part| {
                    scope.spawn(move || {
                        part.iter()
                            .map(|text| self.embed_one_document(text))
                            .collect::<Result<Vec<_>>>()
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| {
                    worker
                        .join()
                        .unwrap_or_else(|payload| panic::resume_unwind(payload))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        parts
            .into_iter()
            .flatten()
            .map(|vector| ChunkedEmbedding::try_new(vec![vector]))
            .collect()
    }
}

#[cfg(test)]
mod tests;
