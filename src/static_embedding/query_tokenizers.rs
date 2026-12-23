use std::{collections::HashMap, fmt};

use anyhow::{Context, Error, Result, bail, ensure};
use serde::{
    Deserialize, Deserializer,
    de::{Error as DeError, MapAccess, Visitor},
};
use serde_json::{Map, Value, json};
use tokenizers::{
    Tokenizer, TruncationParams, canonicalize_value, from_json,
    pipeline::{Model, PreTokenize, PreTokenizer, PreTokenizerScratch, Span, normalize_all},
};

#[derive(Deserialize)]
struct TokenizerFile {
    model: ModelFile,
    #[serde(flatten)]
    components: Map<String, Value>,
}

#[derive(Deserialize)]
struct ModelFile {
    vocab: Vocabulary,
    unk_token: String,
    #[serde(flatten)]
    settings: Map<String, Value>,
}

struct Vocabulary {
    ids: HashMap<Box<str>, u32>,
}

impl<'de> Deserialize<'de> for Vocabulary {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Words;
        impl<'de> Visitor<'de> for Words {
            type Value = Vocabulary;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map of tokens to IDs")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Vocabulary, A::Error> {
                let mut words = Vec::new();
                while let Some((word, id)) = map.next_entry::<Box<str>, u32>()? {
                    if i32::try_from(id).is_err() {
                        return Err(DeError::custom("WordPiece trie IDs must fit in 31 bits"));
                    }
                    words.push((word, id));
                }
                Ok(Vocabulary {
                    ids: words.into_iter().collect(),
                })
            }
        }
        deserializer.deserialize_map(Words)
    }
}

#[derive(Default)]
pub(super) struct TokenScratch {
    pre_tokenizer: PreTokenizerScratch,
    spans: Vec<Span>,
    candidate: String,
}

pub(super) struct WordPieceLookup {
    vocab: Vocabulary,
    pipeline: Tokenizer,
    unknown: u32,
    prefix: String,
    max_chars: Option<usize>,
    max_bytes: Box<[usize]>,
}

fn leading_pair(word: &str) -> Option<usize> {
    word.as_bytes()
        .first_chunk()
        .copied()
        .map(u16::from_le_bytes)
        .map(usize::from)
}

impl WordPieceLookup {
    pub(super) fn parse(json: &str) -> Result<Self> {
        let TokenizerFile {
            model,
            mut components,
        } = serde_json::from_str(json)?;
        let ModelFile {
            vocab,
            unk_token,
            mut settings,
        } = model;
        let unknown = *vocab
            .ids
            .get(unk_token.as_str())
            .context("missing unknown token")?;
        settings.insert("vocab".into(), json!({(unk_token.as_str()): unknown}));
        settings.insert("unk_token".into(), unk_token.into());
        components.insert("model".into(), settings.into());
        let mut config = Value::Object(components);
        canonicalize_value(&mut config)?;
        let pipeline = from_json(&config.to_string()).map_err(Error::from_boxed)?;
        let Model::WordPiece(model) = pipeline.get_model() else {
            bail!("expected WordPiece");
        };
        ensure!(
            matches!(pipeline.get_pre_tokenizer(), PreTokenizer::Bert(_))
                && pipeline.get_piece_normalizer().is_none()
                && pipeline.get_added_vocabulary().is_empty()
                && pipeline
                    .get_truncation()
                    .is_none_or(|t| *t == TruncationParams::new(t.max_length)),
            "unsupported WordPiece pipeline"
        );
        let prefix = model.continuing_subword_prefix();
        let mut max_bytes = vec![1; usize::from(u16::MAX) + 1].into_boxed_slice();
        for word in vocab.ids.keys() {
            for piece in [Some(word.as_ref()), word.strip_prefix(prefix)]
                .into_iter()
                .flatten()
            {
                if let Some(pair) = leading_pair(piece) {
                    max_bytes[pair] = max_bytes[pair].max(piece.len());
                }
            }
        }
        Ok(Self {
            max_bytes,
            vocab,
            unknown,
            prefix: prefix.to_owned(),
            max_chars: model.max_input_chars_per_word(),
            pipeline,
        })
    }

    pub(super) fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.ids.get(token).copied()
    }

    pub(super) fn ids(&self, text: &str, scratch: &mut TokenScratch) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let text =
            normalize_all(self.pipeline.get_normalizers(), text).map_err(Error::from_boxed)?;
        ensure!(
            u32::try_from(text.len()).is_ok(),
            "normalized text exceeds span limit"
        );
        scratch.spans.clear();
        self.pipeline
            .get_pre_tokenizer()
            .pre_tokenize(&text, &mut scratch.pre_tokenizer, &mut scratch.spans)
            .map_err(Error::from_boxed)?;
        let mut ids = Vec::with_capacity(scratch.spans.len());
        for span in &scratch.spans {
            let word = &text[span.range()];
            let start = ids.len();
            if !self.append_word(word, &mut scratch.candidate, &mut ids) {
                ids.truncate(start);
                ids.push(self.unknown);
            }
        }
        if let Some(limit) = self.pipeline.get_truncation() {
            ids.truncate(limit.max_length);
        }
        Ok(ids)
    }

    fn append_word(&self, mut word: &str, candidate: &mut String, ids: &mut Vec<u32>) -> bool {
        if self.max_chars.is_some_and(|max| word.chars().count() > max) {
            return false;
        }
        let mut prefix = 0;
        while !word.is_empty() {
            let budget = leading_pair(word).map_or(1, |pair| self.max_bytes[pair]);
            let rest = &word[..word.floor_char_boundary(budget)];
            let mut piece = if prefix == 0 {
                rest
            } else {
                candidate.clear();
                candidate.push_str(&self.prefix);
                candidate.push_str(rest);
                candidate.as_str()
            };
            loop {
                if piece.len() <= prefix {
                    return false;
                }
                if let Some(id) = self.token_to_id(piece) {
                    ids.push(id);
                    word = &word[piece.len() - prefix..];
                    break;
                }
                piece = &piece[..piece.floor_char_boundary(piece.len() - 1)];
            }
            prefix = self.prefix.len();
        }
        true
    }
}

#[cfg(test)]
mod tests;
