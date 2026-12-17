use serde_json::json;

pub const ZERO_WIDTH_JOINER: &str = "\u{200d}";

pub fn tokenizer_json(padding: bool) -> serde_json::Value {
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": padding.then(|| json!({
            "strategy": {"Fixed": 8},
            "direction": "Right",
            "pad_to_multiple_of": null,
            "pad_id": 3,
            "pad_type_id": 0,
            "pad_token": "extra"
        })),
        "added_tokens": [],
        "normalizer": {"type": "Replace", "pattern": {"String": ZERO_WIDTH_JOINER}, "content": ""},
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "extra": 3},
            "unk_token": "[UNK]"
        }
    })
}

pub fn safetensors(tensor: &serde_json::Value, data: &[u8]) -> Vec<u8> {
    let header = json!({"__metadata__": {"format": "pt"}, "embedding.weight": tensor}).to_string();
    let mut bytes = u64::try_from(header.len()).unwrap().to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(data);
    bytes
}
