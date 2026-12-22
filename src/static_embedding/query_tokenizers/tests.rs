use super::*;
use crate::static_embedding::{MAX_NARROWED_QUERY_BYTES, Tokenizers, token_ids};
use std::env;
use tempfile::NamedTempFile;
use tokenizers::from_file;

const FRAGMENTS: [&str; 37] = [
    "認証",
    "検索の順位付け",
    "データベース",
    "ガギグ",
    "ハ\u{309a}ン",
    "か\u{3099}",
    "ｶﾞｷﾞ",
    "ﾃｽﾄ",
    "ＡＢＣ１２",
    "Café",
    "CAFE\u{301}",
    "naïve",
    "Straße",
    "İstanbul",
    "ΑΣ",
    "한국어",
    "👩\u{200d}💻",
    "🦀",
    "\u{200d}",
    "\0",
    "\u{fffd}",
    "unaffable",
    "unaffected",
    "tokenizers",
    "main.rs",
    "--no-cache",
    "[UNK]",
    "##ing",
    "#",
    "_",
    "。",
    "\"",
    "\\",
    " ",
    "\t",
    "\u{3000}",
    "\n",
];

fn mixed_texts(count: usize) -> impl Iterator<Item = String> {
    let mut state = 1_u32;
    let mut below = move |limit: usize| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 16) as usize % limit
    };
    (0..count).map(move |_| {
        (0..=below(6))
            .map(|_| FRAGMENTS[below(FRAGMENTS.len())])
            .collect()
    })
}

fn assert_queries_match_the_complete_vocabulary(path: &Path, mixed: usize) {
    let complete = from_file(path).unwrap();
    let tokenizers = Tokenizers::open(path).unwrap();
    let texts = FRAGMENTS
        .map(str::to_owned)
        .into_iter()
        .chain([String::new(), "tokenizers".repeat(11)])
        .chain(mixed_texts(mixed));
    for text in texts {
        let ids = tokenizers.query_ids(&text).unwrap();
        assert_eq!(ids, token_ids(&complete, &text).unwrap(), "{text:?}");
    }
    assert!(tokenizers.complete.get().is_none());

    let long = "認証 unaffable ".repeat(MAX_NARROWED_QUERY_BYTES / 16);
    let ids = tokenizers.query_ids(&long).unwrap();
    assert_eq!(ids, token_ids(&complete, &long).unwrap());
    assert!(tokenizers.complete.get().is_some());
}

fn word_piece_json() -> Value {
    let tokens = [
        "[UNK]",
        "認",
        "証",
        "検",
        "索",
        "順",
        "位",
        "付",
        "の",
        "け",
        "テ",
        "##ー",
        "##タ",
        "データ",
        "ー",
        "##ータ",
        "##ヘ",
        "##ース",
        "カ",
        "##キ",
        "##ク",
        "カキ",
        "ハン",
        "か",
        "ｶ",
        "##ﾞ",
        "##ｷ",
        "ﾃｽ",
        "##ﾄ",
        "ａｂ",
        "##ｃ",
        "##１２",
        "cafe",
        "caf",
        "##e",
        "na",
        "##ive",
        "stra",
        "##ß",
        "##e",
        "is",
        "##tan",
        "##bul",
        "α",
        "##σ",
        "🦀",
        "un",
        "##aff",
        "##able",
        "unaffected",
        "token",
        "##izer",
        "##izers",
        "##s",
        "main",
        ".",
        "rs",
        "-",
        "no",
        "cache",
        "[",
        "]",
        "unk",
        "#",
        "##",
        "ing",
        "##ing",
        "_",
        "。",
        "\"",
        "\\",
    ];
    let vocab: HashMap<_, _> = tokens.into_iter().zip(0..).collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": {
            "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true,
            "strip_accents": true, "lowercase": true
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100, "vocab": vocab
        }
    })
}

fn written(json: &Value) -> NamedTempFile {
    let file = NamedTempFile::new().unwrap();
    fs::write(file.path(), json.to_string()).unwrap();
    file
}

#[test]
fn a_query_has_the_same_tokens_under_the_narrowed_and_the_complete_vocabulary() {
    let file = written(&word_piece_json());
    assert_queries_match_the_complete_vocabulary(file.path(), 200);
    let narrowed = QueryTokenizers::open(file.path()).unwrap();
    let mut vocab: Vec<_> = narrowed
        .for_text("Hello Cafés")
        .unwrap()
        .get_vocab(true)
        .map(|(token, _)| token)
        .collect();
    vocab.sort();
    assert_eq!(vocab, ["##e", "##s", "[UNK]", "caf", "cafe"]);
}

#[test]
fn a_tokenizer_whose_words_may_differ_from_the_query_text_always_uses_the_complete_vocabulary() {
    let added = json!([{
        "id": 0, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false,
        "normalized": false, "special": true
    }]);
    let words =
        json!({"type": "WordLevel", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "cafe": 1}});
    for (key, value) in [
        ("added_tokens", added),
        ("pre_tokenizer", json!({"type": "Whitespace"})),
        ("piece_normalizer", json!({"type": "PrefixSpace"})),
        ("model", words),
    ] {
        let mut json = word_piece_json();
        json["version"] = "2.0".into();
        json[key] = value;
        let file = written(&json);
        let tokenizers = Tokenizers::open(file.path()).unwrap();
        assert!(tokenizers.for_queries.is_none(), "{key}");
        let complete = from_file(file.path()).unwrap();
        for text in ["Café [UNK]", "main.rs"] {
            let ids = tokenizers.query_ids(text).unwrap();
            assert_eq!(ids, token_ids(&complete, text).unwrap(), "{key}: {text}");
        }
    }
}

#[test]
#[ignore = "requires explicitly staged public model artifacts"]
fn public_model_contract_gives_narrowed_queries_the_same_tokens() {
    let root = env::var_os("RECALL_MODEL_DIR").expect("explicit public model directory");
    assert_queries_match_the_complete_vocabulary(&Path::new(&root).join("tokenizer.json"), 100);
}
