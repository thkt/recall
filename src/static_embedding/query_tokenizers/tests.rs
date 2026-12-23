use super::*;
use crate::static_embedding::{Tokenizers, token_ids};
use std::{env, fs, path::Path};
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
    let mut scratch = TokenScratch::default();
    for text in texts {
        let ids = tokenizers.ids(&text, &mut scratch).unwrap();
        assert_eq!(ids, token_ids(&complete, &text).unwrap(), "{text:?}");
    }
    assert!(matches!(tokenizers, Tokenizers::WordPiece(_)));
    for text in [
        "認証 unaffable ".repeat(12000),
        "Cafés main.rs ".repeat(1200),
        "a".repeat(16385),
    ] {
        assert_eq!(
            tokenizers.ids(&text, &mut scratch).unwrap(),
            token_ids(&complete, &text).unwrap()
        );
    }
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
fn a_query_has_the_same_tokens_under_the_direct_and_the_complete_vocabulary() {
    let file = written(&word_piece_json());
    assert_queries_match_the_complete_vocabulary(file.path(), 200);
}

#[test]
fn empty_input_skips_normalizers_that_insert_text() {
    let mut json = word_piece_json();
    json["normalizer"] = json!({"type":"Replace","pattern":{"Regex":"^$"},"content":"cafe"});
    let file = written(&json);
    let direct = Tokenizers::open(file.path()).unwrap();
    assert!(matches!(direct, Tokenizers::WordPiece(_)));
    assert_eq!(
        direct.ids("", &mut TokenScratch::default()).unwrap(),
        token_ids(&from_file(file.path()).unwrap(), "").unwrap()
    );
}

#[test]
fn literal_prefixes_and_continuations_keep_distinct_ids() {
    let mut json = word_piece_json();
    json["normalizer"]["strip_accents"] = json!(false);
    json["model"]["continuing_subword_prefix"] = json!("pré");
    json["model"]["vocab"] = json!({
        "[UNK]": 0, "a": 1, "b": 2, "préb": 3, "prépréb": 4, "pré": 5, "\\": 6
    });
    let file = written(&json);
    let escaped = json.to_string().replace("préb", r"pré\u0062");
    let direct = WordPieceLookup::parse(&escaped).unwrap();
    let standard = from_file(file.path()).unwrap();
    for text in ["b", "préb", "ab", "apréb", "pré", "apré", "prépréb", "a\\b"] {
        assert_eq!(direct.token_to_id(text), standard.token_to_id(text));
        assert_eq!(
            direct.ids(text, &mut TokenScratch::default()).unwrap(),
            token_ids(&standard, text).unwrap(),
            "{text}"
        );
    }
}

#[test]
fn continuation_failure_and_truncation_match_the_standard_tokenizer() {
    let mut json = word_piece_json();
    json["model"]["continuing_subword_prefix"] = json!("続");
    json["model"]["vocab"]["続s"] = json!(120);
    json["model"]["vocab"]["続ésuffix"] = json!(121);
    json["normalizer"]["strip_accents"] = json!(false);
    json["truncation"] =
        json!({"direction":"Right","max_length":3,"stride":0,"strategy":"LongestFirst"});
    let file = written(&json);
    let direct = Tokenizers::open(file.path()).unwrap();
    assert!(matches!(direct, Tokenizers::WordPiece(_)));
    let complete = from_file(file.path()).unwrap();
    for text in ["cafes", "cafesx", "cafes cafes", "認証 cafes", "cafésuffix"] {
        assert_eq!(
            direct.ids(text, &mut TokenScratch::default()).unwrap(),
            token_ids(&complete, text).unwrap()
        );
    }
}

#[test]
fn unrestricted_words_and_custom_truncation_match_the_standard_tokenizer() {
    let mut json = word_piece_json();
    json["model"]["continuing_subword_prefix"] = json!("");
    json["model"]["max_input_chars_per_word"] = Value::Null;
    let text = "cafe".repeat(32);
    for (strategy, length, stride, direct) in [
        ("LongestFirst", 64, 0, true),
        ("LongestFirst", 0, 0, true),
        ("LongestFirst", 4, 1, false),
        ("OnlyFirst", 4, 0, false),
        ("OnlySecond", 4, 0, false),
    ] {
        json["truncation"] = json!({
            "direction": "Right", "max_length": length, "stride": stride, "strategy": strategy
        });
        let file = written(&json);
        let tokenizer = Tokenizers::open(file.path()).unwrap();
        assert_eq!(matches!(tokenizer, Tokenizers::WordPiece(_)), direct);
        let standard = from_file(file.path()).unwrap();
        match token_ids(&standard, &text) {
            Ok(ids) => assert_eq!(
                tokenizer.ids(&text, &mut TokenScratch::default()).unwrap(),
                ids
            ),
            Err(_) => assert!(tokenizer.ids(&text, &mut TokenScratch::default()).is_err()),
        }
    }
}

#[test]
fn an_unused_id_outside_the_wordpiece_trie_range_cannot_bypass_validation() {
    let mut json = word_piece_json();
    json["model"]["vocab"]["unused"] = json!(1_u32 << 31);
    let file = written(&json);
    assert!(Tokenizers::open(file.path()).is_err());
}

#[test]
fn an_array_cannot_be_used_as_a_wordpiece_vocabulary() {
    let mut json = word_piece_json();
    json["model"]["vocab"] = json!([["[UNK]", 0]]);
    assert!(WordPieceLookup::parse(&json.to_string()).is_err());
}

#[test]
fn the_longest_multibyte_word_keeps_its_id_in_a_direct_tokenizer() {
    let mut json = word_piece_json();
    let word = "éééééééééé";
    json["normalizer"]["strip_accents"] = json!(false);
    json["model"]["vocab"][word] = json!(100);
    let tokenizer = WordPieceLookup::parse(&json.to_string()).unwrap();
    assert_eq!(
        tokenizer.ids(word, &mut TokenScratch::default()).unwrap(),
        [100]
    );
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
        (
            "truncation",
            json!({"direction":"Left","max_length":1,"stride":0,"strategy":"LongestFirst"}),
        ),
        ("pre_tokenizer", json!({"type": "Whitespace"})),
        ("piece_normalizer", json!({"type": "PrefixSpace"})),
        ("model", words),
    ] {
        let mut json = word_piece_json();
        json["version"] = "2.0".into();
        json[key] = value;
        let file = written(&json);
        let tokenizers = Tokenizers::open(file.path()).unwrap();
        assert!(matches!(tokenizers, Tokenizers::Standard(_)), "{key}");
        let complete = from_file(file.path()).unwrap();
        for text in ["Café [UNK]", "main.rs"] {
            let ids = tokenizers.ids(text, &mut TokenScratch::default()).unwrap();
            assert_eq!(ids, token_ids(&complete, text).unwrap(), "{key}: {text}");
        }
    }
}

#[test]
#[ignore = "requires explicitly staged public model artifacts"]
fn public_model_contract_gives_direct_queries_the_same_tokens() {
    let root = env::var_os("RECALL_MODEL_DIR").expect("explicit public model directory");
    assert_queries_match_the_complete_vocabulary(&Path::new(&root).join("tokenizer.json"), 100);
}
