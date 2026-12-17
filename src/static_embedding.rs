use crate::embedding::{EMBEDDING_DIMS, Embed, EmbedError};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    array,
    fs::File,
    io::{self, BufReader, Read},
    num::NonZeroUsize,
    panic,
    path::Path,
    thread,
};
use tokenizers::{EncodeOptions, Tokenizer, from_file};

const WEIGHTS_TENSOR: &str = "embedding.weight";

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub enum Encoder {
    #[serde(rename = "recall-static-safetensors-f16-v1")]
    F16,
    #[serde(rename = "recall-static-safetensors-f32-v1")]
    F32,
}

#[derive(Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

enum Weights {
    F16 {
        rows: Vec<[u16; EMBEDDING_DIMS]>,
        halves: Vec<f32>,
    },
    F32(Vec<[f32; EMBEDDING_DIMS]>),
}

pub struct StaticEmbedding {
    weights: Weights,
    unknown: u32,
    tokenizer: Tokenizer,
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

fn read_rows<T, const N: usize>(
    mut file: impl Read,
    vocab: usize,
    width: usize,
    decode: fn([u8; N]) -> T,
) -> Result<Vec<[T; EMBEDDING_DIMS]>> {
    let mut row = vec![0; width * N];
    let mut rows = Vec::with_capacity(vocab);
    for _ in 0..vocab {
        file.read_exact(&mut row)?;
        let (cells, _) = row.as_chunks::<N>();
        rows.push(array::from_fn(|i| decode(cells[i])));
    }
    Ok(rows)
}

fn read_weights(path: &Path, encoder: Encoder, unknown: u32) -> Result<Weights> {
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
    let (dtype, bytes) = match encoder {
        Encoder::F16 => ("F16", 2),
        Encoder::F32 => ("F32", 4),
    };
    ensure!(
        info.dtype == dtype && width >= EMBEDDING_DIMS && vocab > 0,
        "{WEIGHTS_TENSOR} must be {dtype} with at least {EMBEDDING_DIMS} columns, not {} {:?}",
        info.dtype,
        info.shape
    );
    ensure!(
        usize::try_from(unknown)? < vocab,
        "unknown token is outside the weights"
    );
    let [start, end] = info.data_offsets;
    let size = vocab
        .checked_mul(width)
        .and_then(|n| n.checked_mul(bytes))
        .context("weight matrix size overflow")?;
    ensure!(
        end.checked_sub(start) == Some(u64::try_from(size)?),
        "{WEIGHTS_TENSOR} offsets do not match its shape"
    );
    let data_len = file
        .get_ref()
        .metadata()?
        .len()
        .saturating_sub(8 + u64::try_from(header_len)?);
    ensure!(end <= data_len, "weight data is truncated");
    io::copy(&mut (&mut file).take(start), &mut io::sink())?;
    Ok(match encoder {
        Encoder::F16 => Weights::F16 {
            rows: read_rows(file, vocab, width, u16::from_le_bytes)?,
            halves: (0..=u16::MAX).map(f16_to_f32).collect(),
        },
        Encoder::F32 => Weights::F32(read_rows(file, vocab, width, f32::from_le_bytes)?),
    })
}

impl StaticEmbedding {
    pub fn load(weights: &Path, tokenizer: &Path, encoder: Encoder) -> Result<Self> {
        let tokenizer = from_file(tokenizer).map_err(anyhow::Error::from_boxed)?;
        let token = match encoder {
            Encoder::F16 => "[UNK]",
            Encoder::F32 => "<unk>",
        };
        let unknown = tokenizer
            .token_to_id(token)
            .with_context(|| format!("tokenizer has no {token} token"))?;
        Ok(Self {
            weights: read_weights(weights, encoder, unknown)?,
            unknown,
            tokenizer,
        })
    }

    fn token_ids(&self, text: &str) -> Result<Vec<u32>> {
        let options = EncodeOptions::no_specials().without_padding();
        let encodings = self
            .tokenizer
            .encode(text, &options)
            .wait()
            .map_err(anyhow::Error::from_boxed)?;
        Ok(encodings
            .first()
            .context("tokenizer returned no encoding")?
            .ids()
            .to_vec())
    }

    fn pool(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut sum = vec![0.0_f32; EMBEDDING_DIMS];
        for &id in ids {
            let id = usize::try_from(id)?;
            let missing = || format!("token id {id} is outside the weights");
            match &self.weights {
                Weights::F16 { rows, halves } => {
                    for (total, &half) in sum.iter_mut().zip(rows.get(id).with_context(missing)?) {
                        *total += halves[usize::from(half)];
                    }
                }
                Weights::F32(rows) => {
                    for (total, &value) in sum.iter_mut().zip(rows.get(id).with_context(missing)?) {
                        *total += value;
                    }
                }
            }
        }
        let norm = sum.iter().map(|x| x * x).sum::<f32>().sqrt();
        ensure!(norm.is_normal(), "embedding has no direction");
        Ok(sum.into_iter().map(|x| x / norm).collect())
    }

    fn embed_one_document(&self, text: &str) -> Result<Vec<f32>> {
        let ids = self.token_ids(text)?;
        if ids.is_empty() {
            return self.pool(&[self.unknown]);
        }
        self.pool(&ids)
    }
}

impl Embed for StaticEmbedding {
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let ids = self.token_ids(text)?;
        if ids.is_empty() {
            return Err(EmbedError::NoTokens);
        }
        Ok(self.pool(&ids)?)
    }

    fn embed_documents_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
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
        Ok(parts.into_iter().flatten().collect())
    }
}

#[cfg(test)]
mod tests;
