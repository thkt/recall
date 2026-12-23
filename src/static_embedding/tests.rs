use super::*;
use crate::embedder::quantize_int8;
use serde_json::json;
use std::{env, fs};

const WIDTH: usize = EMBEDDING_DIMS + 8;
const ONE: u16 = 0x3c00;
const TWO: u16 = 0x4000;
#[path = "../../tests/support/static_model.rs"]
mod static_model;
use static_model::{ZERO_WIDTH_JOINER, safetensors, tokenizer_json};

fn weights(rows: &[[(usize, u16); 2]]) -> Vec<u8> {
    let mut data = Vec::new();
    for cells in rows {
        let mut row = vec![0_u16; WIDTH];
        row[EMBEDDING_DIMS..].fill(ONE);
        for &(column, value) in cells {
            row[column] = value;
        }
        data.extend(row.iter().flat_map(|half| half.to_le_bytes()));
    }
    data
}

fn fixture_rows() -> Vec<u8> {
    weights(&[
        [(0, ONE), (0, ONE)],
        [(1, TWO), (1, TWO)],
        [(2, TWO), (2, TWO)],
        [(4, TWO), (4, TWO)],
    ])
}

struct Fixture {
    dir: tempfile::TempDir,
}

impl Fixture {
    fn new(padding: bool) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let data = fixture_rows();
        let tensor = json!({"dtype": "F16", "shape": [4, WIDTH], "data_offsets": [0, data.len()]});
        fs::write(
            dir.path().join("model.safetensors"),
            safetensors(&tensor, &data),
        )
        .unwrap();
        fs::write(
            dir.path().join("tokenizer.json"),
            tokenizer_json(padding).to_string(),
        )
        .unwrap();
        Self { dir }
    }

    fn try_load(&self) -> Result<StaticEmbedding> {
        StaticEmbedding::load(
            &self.dir.path().join("model.safetensors"),
            &self.dir.path().join("tokenizer.json"),
            Encoder::F16,
        )
    }

    fn load(&self) -> StaticEmbedding {
        self.try_load().unwrap()
    }
}

fn unit(components: &[(usize, f32)]) -> Vec<f32> {
    let norm = components.iter().map(|(_, x)| x * x).sum::<f32>().sqrt();
    let mut vector = vec![0.0; EMBEDDING_DIMS];
    for &(column, value) in components {
        vector[column] = value / norm;
    }
    vector
}

fn document(model: &StaticEmbedding, text: &str) -> Vec<f32> {
    let [vector] = <[Vec<f32>; 1]>::try_from(model.embed_documents_batch(&[text]).unwrap())
        .unwrap_or_else(|vectors| panic!("{text:?}: {} vectors", vectors.len()));
    vector
}

#[test]
fn half_precision_bits_decode_to_their_ieee_values() {
    for (bits, expected) in [
        (0x0000, 0.0),
        (0x3c00, 1.0),
        (0xc000, -2.0),
        (0x3555, 0.333_251_95),
        (0x7bff, 65504.0),
        (0x0001, 2.0_f32.powi(-24)),
        (0x03ff, 1023.0 * 2.0_f32.powi(-24)),
        (0x8001, -(2.0_f32.powi(-24))),
        (0x7c00, f32::INFINITY),
        (0xfc00, f32::NEG_INFINITY),
    ] {
        assert_eq!(
            f16_to_f32(bits).to_bits(),
            f32::to_bits(expected),
            "{bits:#06x}"
        );
    }
    assert!(f16_to_f32(0x7e00).is_nan());
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0_f32).to_bits());
}

#[test]
fn a_text_is_the_normalized_sum_of_the_first_512_columns_of_its_token_rows_including_unknown() {
    let model = Fixture::new(false).load();
    for (text, expected) in [
        ("hello world", unit(&[(1, 2.0), (2, 2.0)])),
        ("hello hello world", unit(&[(1, 4.0), (2, 2.0)])),
        ("hello quokka", unit(&[(0, 1.0), (1, 2.0)])),
    ] {
        assert_eq!(document(&model, text), expected, "{text}");
        assert_eq!(model.embed_query(text).unwrap(), expected, "{text}");
    }
}

#[test]
fn padding_configured_in_the_tokenizer_file_never_adds_rows() {
    let model = Fixture::new(true).load();
    assert_eq!(document(&model, "hello"), unit(&[(1, 1.0)]));
}

#[test]
fn a_document_without_tokens_is_embedded_as_the_unknown_row_and_a_query_without_tokens_has_no_vector()
 {
    let model = Fixture::new(false).load();
    for text in [ZERO_WIDTH_JOINER, "   \n", ""] {
        let vector = document(&model, text);
        assert_eq!(vector, unit(&[(0, 1.0)]), "{text:?}");
        assert!(quantize_int8(vector).iter().any(|&level| level != 0));
        assert!(matches!(model.embed_query(text), Err(EmbedError::NoTokens)));
    }
}

fn word_piece_fixture() -> Fixture {
    let fixture = Fixture::new(false);
    let mut json = tokenizer_json(false);
    json["pre_tokenizer"] = json!({"type": "BertPreTokenizer"});
    json["model"] = json!({
        "type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100,
        "vocab": {"[UNK]": 0, "hello": 1, "##s": 2, "認": 3}
    });
    fs::write(fixture.dir.path().join("tokenizer.json"), json.to_string()).unwrap();
    fixture
}

#[test]
fn word_piece_batches_match_single_documents_after_the_model_file_is_removed() {
    let fixture = word_piece_fixture();
    let model = fixture.load();
    model.probe_document().unwrap();
    fs::remove_file(fixture.dir.path().join("tokenizer.json")).unwrap();
    let long = "hellos 認 ".repeat(2000);
    let texts = ["hellos", ZERO_WIDTH_JOINER, "認", "unknown", &long];
    let singles = texts.map(|text| document(&model, text));
    assert_eq!(singles[1], unit(&[(0, 1.0)]));
    assert_eq!(model.embed_documents_batch(&texts).unwrap(), singles);
    let batch = model.embed_documents_batch(&texts.repeat(26)).unwrap();
    assert_eq!(batch.len(), 130);
    for group in batch.chunks(texts.len()) {
        assert_eq!(group, singles);
    }
}

#[test]
fn a_batch_returns_one_vector_per_text_in_order_across_threads() {
    let model = Fixture::new(false).load();
    let texts: Vec<&str> = ["hello", "world", "hello world", ZERO_WIDTH_JOINER]
        .into_iter()
        .cycle()
        .take(70)
        .collect();
    let batch = model.embed_documents_batch(&texts).unwrap();
    assert_eq!(batch.len(), texts.len());
    for (embedding, text) in batch.iter().zip(&texts) {
        assert_eq!(*embedding, document(&model, text), "{text:?}");
    }
    assert!(model.embed_documents_batch(&[]).unwrap().is_empty());
    model.probe_document().unwrap();
}

#[test]
fn only_the_rows_of_embedded_tokens_are_read_from_the_tensor_offset() {
    let fixture = Fixture::new(false);
    let data = fixture_rows();
    let preceding = [0xff; 6];
    let offsets = [preceding.len(), preceding.len() + data.len()];
    let tensor = json!({"dtype": "F16", "shape": [4, WIDTH], "data_offsets": offsets});
    fs::write(
        fixture.dir.path().join("model.safetensors"),
        safetensors(&tensor, &[&preceding[..], &data].concat()),
    )
    .unwrap();
    let model = fixture.load();
    let loaded = || -> Vec<bool> {
        let rows = model.weights.rows.iter();
        rows.map(|row| row.get().is_some()).collect()
    };
    assert_eq!(loaded(), [false; 4]);
    for _ in 0..2 {
        assert_eq!(model.embed_query("hello").unwrap(), unit(&[(1, 1.0)]));
        assert_eq!(loaded(), [false, true, false, false]);
    }
}

#[test]
fn malformed_weights_are_rejected_with_the_reason() {
    let data = fixture_rows();
    let fixture = Fixture::new(false);
    let path = fixture.dir.path().join("model.safetensors");
    let tensor = |dtype: &str, shape: serde_json::Value, end: usize| json!({"dtype": dtype, "shape": shape, "data_offsets": [0, end]});
    let len = data.len();
    for (bytes, reason) in [
        (
            safetensors(&tensor("F32", json!([4, WIDTH]), len), &data),
            "must be F16",
        ),
        (
            safetensors(&tensor("F16", json!([4 * WIDTH]), len), &data),
            "must be a matrix",
        ),
        (
            safetensors(
                &tensor(
                    "F16",
                    json!([4, EMBEDDING_DIMS - 1]),
                    8 * (EMBEDDING_DIMS - 1),
                ),
                &data,
            ),
            "at least 512 columns",
        ),
        (
            safetensors(&tensor("F16", json!([4, WIDTH]), len - 2), &data),
            "offsets do not match",
        ),
        (
            safetensors(&tensor("F16", json!([4, WIDTH]), len), &data[..len - 1]),
            "weight data is truncated",
        ),
        (
            {
                let mut bytes = safetensors(&tensor("F16", json!([4, WIDTH]), len), &data);
                let header =
                    String::from_utf8_lossy(&bytes).replace("embedding.weight", "embedding.weighs");
                bytes = header.into_bytes();
                bytes
            },
            "has no embedding.weight",
        ),
        ((u64::MAX).to_le_bytes().to_vec(), "header is too large"),
    ] {
        fs::write(&path, bytes).unwrap();
        let error = fixture.try_load().err().unwrap();
        assert!(error.to_string().contains(reason), "{reason}: {error:#}");
    }
}

#[test]
fn a_tokenizer_without_the_unknown_token_or_with_ids_past_the_weights_is_rejected() {
    let fixture = Fixture::new(false);
    let tokenizer = fixture.dir.path().join("tokenizer.json");
    let mut json = tokenizer_json(false);
    json["model"]["vocab"] = json!({"[MISSING]": 0, "hello": 1});
    json["model"]["unk_token"] = json!("[MISSING]");
    fs::write(&tokenizer, json.to_string()).unwrap();
    let error = fixture.try_load().err().unwrap();
    assert!(error.to_string().contains("no [UNK] token"), "{error:#}");

    let mut json = tokenizer_json(false);
    json["model"]["vocab"]["outside"] = json!(4);
    fs::write(&tokenizer, json.to_string()).unwrap();
    let model = fixture.load();
    let error = model.embed_query("outside").unwrap_err();
    assert!(
        error.to_string().contains("outside the weights"),
        "{error:#}"
    );
    assert!(model.embed_documents_batch(&["hello outside"]).is_err());
}

#[test]
fn every_indexed_chunk_is_stored_as_one_nonzero_512_wide_vector() {
    use crate::db::setup_test_db;
    use crate::embedder::{embed_pending_observed, pending_count};
    use crate::index_observer::Observer;
    use crate::test_support::TestSql as _;

    let model = Fixture::new(false).load();
    let (_dir, mut conn) = setup_test_db();
    conn.seed_session("s1");
    let texts = ["hello world", ZERO_WIDTH_JOINER, "quokka", "hello\n\nworld"];
    for (id, text) in (1..).zip(texts) {
        conn.seed_chunk(id, text);
    }
    let observer = Observer::with_reporter(|_, _| {});
    let result = embed_pending_observed(&mut conn, &model, &observer).unwrap();
    assert_eq!((result.embedded, result.failed_count), (texts.len(), 0));
    assert_eq!(pending_count(&conn).unwrap(), 0);
    let stored: Vec<(i64, Vec<u8>)> = conn.rows(
        "SELECT rowid, embedding FROM vec_chunks ORDER BY rowid",
        [],
        |row| Ok((row.get(0)?, row.get(1)?)),
    );
    assert_eq!(
        stored.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        [1, 2, 3, 4]
    );
    conn.assert_count("qa_chunks WHERE embedded = 1", 4);
    for (id, bytes) in &stored {
        assert_eq!(bytes.len(), EMBEDDING_DIMS, "{id}");
        assert!(bytes.iter().any(|&level| level != 0), "{id}");
    }
}

const REFERENCE_INT8: [(&str, &str); 3] = [
    (
        "locked out after losing credentials",
        "05100804faf2fff700fd08140a120f01e012fa0b12f1f10b09e5ce120509fc0b0a090a02fbf9d405f7070206f30404f9fcf3f5fa0af60b1201ff000e07080012020c20fef8e8ebf3fd09fd0ffdeeef0803e005ff06fef0edfeec1214fdfdf8e0f0f20e14060ffef40700fef7f5f7f80709f8fc1b06f900ee03f9081b0a07ee05e7f006fff304f9fd06f1ef110204fceff3e5fbfa10f903f1f6f6f5ee01f232ff07f4000cfbf3fc020c06fb050703ffe5f5ee060c02faf107faf5f80511080a0d02150c020bfcfae6ea11f5f301ff30070801f42004f3fedef700f6fff40916090109f90201f6f1f6fcf804140efefe08f8f5fcfa03011404faf5fefefef8fdf7f904f40316f8f20c1cf9f1fa020dfef6030112f40bfff8ff13f4f00124f8f6fcfd171ffdef09effe040007e9fcfcfafbfdff00fedb05f4fc06f713010105fff402090cfe06ed0100001d04f2090809010d030a180beefd08fc00eeeff70c08fcf719f7080a0ceffa06ff1a0a0becf10f0ffc100e12fbfcf910f7eafcf410f3fb06080dfef2fe03fb0f0ef7fbe7f119f8f41602ee08f0f8fff9ebefff07fd16001dfd0e0feef81504fff8f2fe0af4f10c130104fff6feeaf90aedfff4faf40bf505f404f40017fcddf600f31a01feffdb0cf6f40df9f0fef31301fef6ecfaf70a19f3f9f904090b0d07020513041cfc230bfc0205ed1612f2031103101e0304e9",
    ),
    (
        "データベースのモデルを移行する",
        "fd0e1ef2060a071608f7ff02e91819f70129fbf9f2d5f9fd0206eff913032deaeff913070bf91dff04fc1ef702090a0af4f20b000a0d110709f4fce8f10b1bf702f41707fb05f5000ef6f9eef3f715fdf715ff04f1e9030b05f9000b0e1011fdfdeef9fcf9ff01f6050806f10d1603fb010817ef0205f003fdf301fdf707fb08f61200f60607f4f6f603ff11200914ef1503fb0cedf7fef90c1606f1f20400f408f206ef0b0217f80f03f5f1f1020006f6120111161429130a1002fffaf101f6080118f6f9f3f40b09f4fbd80601f50fe4fc00020a100cf2e0fefaeb1413f907eff004fb02050006fcf7fb0c06020f10fef4fd03fcf4f624080bf5010b050b0e0709fd06201c11f204fd09e7f10111f202120213ee0805fc04000f090609f0fd0f0d02140b050bfcf0100d0ff60cfc04f5f8f724eeeaf50f0504f6e416fcfcff0207f70ffaf613011af40900fcfb12121301fcfaf009ffeef9ebf2e7fe0af30316fedffaf20e0b09ebf71007f4f3f8f6f9e7020c08e4f5111402f4170f0ef4f5edfc1405f5030102020d0d1109f9fefc0ef1faff05f7fcf0eb05ffec05f5fdfcfe060cf10af8f6f51503f5110707fff103fc0114faff06e0fff70bfafc02ff04f7fc070412f3080a040e1b0af3fd030de5fe11f4020ef5e6fcfa05f9f7fdfbf10b1c0b0110ef0ae8fde8ef0e0beafb0304fefa10fbff00f506f8fdfb14f9010e",
    ),
    (
        "Rust の所有権とライフタイム、そして sqlite-vec の INT8 ベクトル",
        "06f4ee13eaf605f0f30d0bf9f80727011d260503e7fffa0a17fcfb051d031bfaf8ffeffb0cf702fc04ff0200071204f0fc00000e1012f905f7edf6011aff041600f5ffff01f7d3f8010502f7f1effbfcef09fe060e1dfa17f40c0ff2fc05fbea0d130416eefa14180c2501fbf4fefbf2010706f502e8fef7f80000fbfdfc1509effe02ef0d140ef9f80cf8f9052d0f06f9fcf9ed00f1f40306fb19090efe10fafa0cfff4f70d08f5f2fd06ff141311250518e60228111412eae402010a02fb04f712fa05f208070514f0110106001100ebff00f5171515ea1100f1eedbfe11f91408f5ef030a14eaec12fdfc00090de7fb00f50dfd07f41602031103f609021205000c06ea010208f10f0317fb0a0b010f0104ff280710fe00fbea0602fe0dfb0001ecfc040002f904010203fcf8050f01050ffc10eddd030bf5f9f200f8f702fffaf109f3fbf70604ece8fa1000e90afbf90af601f9fe1ef606f7f8fff8fffeeef8f9fe060a021cf4f4f9fbf30aedfe070bf80ef8f4f4fe01f801f40a03f3f60e02fffc0f03f0f305f104050c0e01fefbfefa03f8fc160bf60e00faf9f2ed13f9f40710eefbf3f42cf8ed02f80b03041203f10a0cf904ff13051607041104eef8eaf1f70a05e6f0160bfd06fde912ff08ff07f7f2f40a000d010ef10ef21ced000efc0a01100bdafefdf6fef4f207f4fafbef09050508f7020f150808e3eeff",
    ),
];

fn int8_levels(hex: &str) -> Vec<i8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&hex[i..i + 2], 16)
                .unwrap()
                .cast_signed()
        })
        .collect()
}

#[test]
#[ignore = "requires explicitly staged public model artifacts"]
fn public_model_contract_matches_the_reference_int8_embeddings() {
    let root = env::var_os("RECALL_MODEL_DIR").expect("explicit public model directory");
    let root = Path::new(&root);
    let model = StaticEmbedding::load(
        &root.join("model.safetensors"),
        &root.join("tokenizer.json"),
        Encoder::F16,
    )
    .unwrap();
    for (text, hex) in REFERENCE_INT8 {
        let expected = int8_levels(hex);
        assert_eq!(expected.len(), EMBEDDING_DIMS);
        for vector in [document(&model, text), model.embed_query(text).unwrap()] {
            let actual: Vec<i8> = quantize_int8(vector)
                .into_iter()
                .map(u8::cast_signed)
                .collect();
            let worst = actual
                .iter()
                .zip(&expected)
                .map(|(a, e)| (i16::from(*a) - i16::from(*e)).abs())
                .max();
            assert!(worst <= Some(1), "{text}: worst component error {worst:?}");
        }
    }
    let unknown = document(&model, ZERO_WIDTH_JOINER);
    assert!(unknown.iter().all(|x| *x != 0.0));
    assert!(matches!(
        model.embed_query(ZERO_WIDTH_JOINER),
        Err(EmbedError::NoTokens)
    ));
}

#[test]
fn japanese_weights_use_float_rows_and_the_sentencepiece_unknown_token() {
    let fixture = Fixture::new(false);
    let root = fixture.dir.path();
    let mut data = vec![0u8; 4 * WIDTH * 4];
    for (row, col, value) in [
        (0, 0, 1.0_f32),
        (1, 1, 3.0),
        (2, 2, 4.0),
        (1, EMBEDDING_DIMS, 8.0),
    ] {
        let offset = (row * WIDTH + col) * 4;
        data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    let tensor = json!({"dtype":"F32","shape":[4, WIDTH],"data_offsets":[0,data.len()]});
    fs::write(root.join("model.safetensors"), safetensors(&tensor, &data)).unwrap();
    fs::write(
        root.join("tokenizer.json"),
        tokenizer_json(false).to_string().replace("[UNK]", "<unk>"),
    )
    .unwrap();
    let model = StaticEmbedding::load(
        &root.join("model.safetensors"),
        &root.join("tokenizer.json"),
        Encoder::F32,
    )
    .unwrap();
    let expected = unit(&[(1, 3.0), (2, 4.0)]);
    assert_eq!(model.embed_query("hello world").unwrap(), expected);
    assert_eq!(document(&model, "hello world"), expected);
    assert_eq!(document(&model, ""), unit(&[(0, 1.0)]));
    assert!(matches!(model.embed_query(""), Err(EmbedError::NoTokens)));
}
