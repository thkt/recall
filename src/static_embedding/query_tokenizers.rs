use std::{collections::HashMap, fs, path::Path};

use anyhow::{Context, Error, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokenizers::{
    Tokenizer, from_str,
    pipeline::{Model, PreTokenizer, normalize_all},
};

#[derive(Deserialize)]
struct TokenizerFile {
    model: ModelFile,
    #[serde(flatten)]
    components: Map<String, Value>,
}

#[derive(Deserialize)]
struct ModelFile {
    vocab: HashMap<String, u32>,
    unk_token: String,
    #[serde(flatten)]
    settings: Map<String, Value>,
}

pub(super) struct QueryTokenizers {
    file: TokenizerFile,
    longest_token: usize,
    continuing_prefix: String,
    without_words: Tokenizer,
}

impl TokenizerFile {
    fn tokenizer(&self, tokens: impl IntoIterator<Item = (String, u32)>) -> Result<Tokenizer> {
        let ModelFile {
            vocab,
            unk_token,
            settings,
        } = &self.model;
        let unknown = vocab
            .get(unk_token)
            .context("the vocabulary has no unknown token")?;
        let mut vocab: HashMap<_, _> = tokens.into_iter().collect();
        vocab.insert(unk_token.clone(), *unknown);
        let mut model = settings.clone();
        model.insert("vocab".into(), json!(vocab));
        model.insert("unk_token".into(), json!(unk_token));
        let mut file = self.components.clone();
        file.insert("model".into(), model.into());
        from_str(&Value::from(file).to_string()).map_err(Error::from_boxed)
    }
}

impl QueryTokenizers {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let file: TokenizerFile = serde_json::from_slice(&fs::read(path)?)?;
        let without_words = file.tokenizer([])?;
        let Model::WordPiece(model) = without_words.get_model() else {
            bail!("only a WordPiece vocabulary can be narrowed to a query");
        };
        ensure!(
            matches!(without_words.get_pre_tokenizer(), PreTokenizer::Bert(_))
                && without_words.get_piece_normalizer().is_none()
                && without_words.get_added_vocabulary().is_empty(),
            "words must be plain substrings of the normalized query"
        );
        Ok(Self {
            longest_token: file.model.vocab.keys().map(String::len).max().unwrap_or(0),
            continuing_prefix: model.continuing_subword_prefix().to_owned(),
            file,
            without_words,
        })
    }

    pub(super) fn token_to_id(&self, token: &str) -> Option<u32> {
        self.file.model.vocab.get(token).copied()
    }

    pub(super) fn for_text(&self, text: &str) -> Result<Tokenizer> {
        let normalized =
            normalize_all(self.without_words.get_normalizers(), text).map_err(Error::from_boxed)?;
        let tokens = normalized
            .split_whitespace()
            .flat_map(|word| word.char_indices().map(|(start, _)| &word[start..]))
            .flat_map(|rest| {
                rest.char_indices()
                    .map(|(at, c)| at + c.len_utf8())
                    .take_while(|&end| end <= self.longest_token)
                    .map(|end| &rest[..end])
            })
            .flat_map(|piece| {
                [
                    piece.to_owned(),
                    format!("{}{piece}", self.continuing_prefix),
                ]
            })
            .filter_map(|token| self.token_to_id(&token).map(|id| (token, id)));
        self.file.tokenizer(tokens)
    }
}

#[cfg(test)]
mod tests;
