use crate::embedding::{EMBEDDING_DIMS, Embed, EmbedError};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::Read,
    num::NonZeroUsize,
    os::unix::fs::FileExt,
    panic,
    path::{Path, PathBuf},
    sync::OnceLock,
    thread,
};
use tokenizers::{EncodeOptions, Tokenizer, from_file};

mod query_tokenizers;
use query_tokenizers::QueryTokenizers;

const WEIGHTS_TENSOR: &str = "embedding.weight";
const MAX_NARROWED_QUERY_BYTES: usize = 4096;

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

type WeightRow = [f32; EMBEDDING_DIMS];

struct Weights {
    file: File,
    encoder: Encoder,
    data_start: u64,
    row_bytes: u64,
    rows: Box<[OnceLock<Box<WeightRow>>]>,
}

pub struct StaticEmbedding {
    weights: Weights,
    unknown: u32,
    tokenizers: Tokenizers,
}

struct Tokenizers {
    path: PathBuf,
    complete: OnceLock<Tokenizer>,
    for_queries: Option<QueryTokenizers>,
}

impl Tokenizers {
    fn open(path: &Path) -> Result<Self> {
        let tokenizers = Self {
            path: path.into(),
            complete: OnceLock::new(),
            for_queries: QueryTokenizers::open(path).ok(),
        };
        if tokenizers.for_queries.is_none() {
            tokenizers.complete()?;
        }
        Ok(tokenizers)
    }

    fn complete(&self) -> Result<&Tokenizer> {
        if let Some(tokenizer) = self.complete.get() {
            return Ok(tokenizer);
        }
        let tokenizer = from_file(&self.path).map_err(anyhow::Error::from_boxed)?;
        Ok(self.complete.get_or_init(|| tokenizer))
    }

    fn token_to_id(&self, token: &str) -> Result<Option<u32>> {
        match &self.for_queries {
            Some(tokenizers) => Ok(tokenizers.token_to_id(token)),
            None => Ok(self.complete()?.token_to_id(token)),
        }
    }

    fn query_ids(&self, text: &str) -> Result<Vec<u32>> {
        match &self.for_queries {
            Some(tokenizers)
                if self.complete.get().is_none() && text.len() <= MAX_NARROWED_QUERY_BYTES =>
            {
                token_ids(&tokenizers.for_text(text)?, text)
            }
            _ => token_ids(self.complete()?, text),
        }
    }
}

fn token_ids(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let options = EncodeOptions::no_specials().without_padding();
    let encodings = tokenizer
        .encode(text, &options)
        .wait()
        .map_err(anyhow::Error::from_boxed)?;
    Ok(encodings
        .first()
        .context("tokenizer returned no encoding")?
        .ids()
        .to_vec())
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

impl Weights {
    fn open(path: &Path, encoder: Encoder, unknown: u32) -> Result<Self> {
        let mut file = File::open(path)?;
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
        let header_end = 8 + u64::try_from(header_len)?;
        let data_len = file.metadata()?.len().saturating_sub(header_end);
        ensure!(end <= data_len, "weight data is truncated");
        Ok(Self {
            file,
            encoder,
            data_start: header_end + start,
            row_bytes: u64::try_from(width * bytes)?,
            rows: (0..vocab).map(|_| OnceLock::new()).collect(),
        })
    }

    fn row(&self, id: u32) -> Result<&WeightRow> {
        let cached = usize::try_from(id)
            .ok()
            .and_then(|id| self.rows.get(id))
            .with_context(|| format!("token id {id} is outside the weights"))?;
        if let Some(row) = cached.get() {
            return Ok(row);
        }
        let offset = self.data_start + self.row_bytes * u64::from(id);
        let row = match self.encoder {
            Encoder::F16 => self.read_row(offset, |cell| f16_to_f32(u16::from_le_bytes(cell)))?,
            Encoder::F32 => self.read_row(offset, f32::from_le_bytes)?,
        };
        Ok(cached.get_or_init(|| row))
    }

    fn read_row<const N: usize>(
        &self,
        offset: u64,
        decode: fn([u8; N]) -> f32,
    ) -> Result<Box<WeightRow>> {
        let mut cells = [[0; N]; EMBEDDING_DIMS];
        self.file.read_exact_at(cells.as_flattened_mut(), offset)?;
        Ok(Box::new(cells.map(decode)))
    }
}

impl StaticEmbedding {
    pub fn load(weights: &Path, tokenizer: &Path, encoder: Encoder) -> Result<Self> {
        let tokenizers = Tokenizers::open(tokenizer)?;
        let token = match encoder {
            Encoder::F16 => "[UNK]",
            Encoder::F32 => "<unk>",
        };
        let unknown = tokenizers
            .token_to_id(token)?
            .with_context(|| format!("tokenizer has no {token} token"))?;
        Ok(Self {
            weights: Weights::open(weights, encoder, unknown)?,
            unknown,
            tokenizers,
        })
    }

    fn pool(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut sum = vec![0.0_f32; EMBEDDING_DIMS];
        for &id in ids {
            for (total, value) in sum.iter_mut().zip(self.weights.row(id)?) {
                *total += value;
            }
        }
        let norm = sum.iter().map(|x| x * x).sum::<f32>().sqrt();
        ensure!(norm.is_normal(), "embedding has no direction");
        Ok(sum.into_iter().map(|x| x / norm).collect())
    }

    fn embed_one_document(&self, tokenizer: &Tokenizer, text: &str) -> Result<Vec<f32>> {
        let ids = token_ids(tokenizer, text)?;
        if ids.is_empty() {
            return self.pool(&[self.unknown]);
        }
        self.pool(&ids)
    }
}

impl Embed for StaticEmbedding {
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let ids = self.tokenizers.query_ids(text)?;
        if ids.is_empty() {
            return Err(EmbedError::NoTokens);
        }
        Ok(self.pool(&ids)?)
    }

    fn embed_documents_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        let tokenizer = self.tokenizers.complete()?;
        let threads = thread::available_parallelism().map_or(1, NonZeroUsize::get);
        let per_thread = texts.len().div_ceil(threads).max(1);
        let parts = thread::scope(|scope| {
            let workers: Vec<_> = texts
                .chunks(per_thread)
                .map(|part| {
                    scope.spawn(move || {
                        part.iter()
                            .map(|text| self.embed_one_document(tokenizer, text))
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
