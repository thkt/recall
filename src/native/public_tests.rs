use super::*;
use crate::model::hash_file;
use serde_json::{Value, json};
use std::{env, time::Duration};

fn unit_vector(v: &[f32]) {
    assert_eq!(v.len(), EMBEDDING_DIMS);
    assert!(v.iter().all(|x| x.is_finite()));
    let norm: f64 = v.iter().map(|x| f64::from(*x).powi(2)).sum();
    assert!((norm - 1.).abs() < 1e-5);
}

pub(super) fn verified_model() -> (Gemma, PathBuf) {
    let root =
        env::var_os("RECALL_GEMMA_TEST_ARTIFACT_DIR").expect("explicit public model directory");
    let root = PathBuf::from(root);
    let spec = ModelSpec::default();
    for (name, checksum) in [
        ("model.gguf", &spec.model_sha256),
        ("tokenizer.json", &spec.tokenizer_sha256),
    ] {
        assert_eq!(&hash_file(&root.join(name)).unwrap(), checksum, "{name}");
    }
    let gemma = Gemma::load(&root.join("model.gguf"), &root.join("tokenizer.json"), spec).unwrap();
    (gemma, root)
}

fn query_boundary(gemma: &Gemma, model: &LlamaModel, target: usize) -> Vec<LlamaToken> {
    let (text, expected) = (target - 40..=target)
        .map(|n| "a ".repeat(n))
        .find_map(|text| {
            let raw = model.vocab().tokenize(
                format!("{}{text}", gemma.spec.query_prefix).as_bytes(),
                true,
                false,
            );
            (raw.len() == target).then_some((text, raw))
        })
        .expect("exact tokenizer boundary");
    let tokens = gemma.query_tokens(model, &text).unwrap();
    if target > MAX_TOKENS {
        let (last, prefix) = tokens.split_last().unwrap();
        assert_eq!(prefix, &expected[..MAX_TOKENS - 1]);
        assert_eq!(*last, model.vocab().eos());
    } else {
        assert_eq!(tokens, expected);
    }
    tokens
}

fn check_document_windows(gemma: &Gemma, model: &LlamaModel, text: &str) -> usize {
    let windows = gemma.document_tokens(model, text).unwrap();
    assert!(windows.len() > 1);
    let mut end = 0;
    for window in &windows {
        assert!(window.byte_range.start <= end && !window.byte_range.is_empty());
        let slice = text.get(window.byte_range.clone()).unwrap();
        assert_eq!(
            window.tokens,
            model.vocab().tokenize(
                format!("{}{slice}", gemma.spec.document_prefix).as_bytes(),
                true,
                false
            )
        );
        assert!(window.tokens.len() <= MAX_TOKENS);
        end = end.max(window.byte_range.end);
    }
    assert_eq!(end, text.len());
    windows.len()
}

pub(super) fn check_token_boundaries(gemma: &Gemma, all_lengths: bool, tail: &str) -> Vec<Value> {
    let mut model = gemma.model.lock().unwrap();
    assert!(Gemma::encode(&mut model, &[], &EmbedOptions::default()).is_err());
    let mut checks = Vec::new();
    for target in [511, 512, 513, 8192, 8193] {
        let tokens = query_boundary(gemma, model.borrow_owner(), target);
        if all_lengths || target == 513 {
            let length = tokens.len();
            let vectors =
                Gemma::encode(&mut model, &[(0, tokens)], &EmbedOptions::default()).unwrap();
            unit_vector(&vectors[0]);
            checks.push(json!({"original_tokens":target,"encoded_tokens":length,"passed":true}));
        }
    }
    let text = format!("  {} {tail}\n", "日本語🙂 e\u{301} token ".repeat(2500));
    let windows = check_document_windows(gemma, model.borrow_owner(), &text);
    checks.push(json!({"long_document_UTF8_bytes":text.len(),"windows":windows,"all_bytes_covered":true,"all_retokenized_within_8192":true}));
    checks
}

#[test]
#[ignore = "requires the pinned public model and tokenizer, explicitly staged by CI"]
fn public_model_contract() {
    let (gemma, root) = verified_model();
    let query = gemma
        .embed_query("Find the database rollback instructions")
        .unwrap();
    unit_vector(&query);
    let samples = [
        "Keep the previous database for rollback.",
        "A watercolor landscape with an orange sunset.",
        "",
    ];
    let references = samples.map(|text| gemma.embed_document(text).unwrap());
    for reference in &references {
        unit_vector(&reference.chunks()[0]);
    }
    assert!(
        gemma.tokenizer.get().is_none(),
        "short inputs must not load the offset tokenizer"
    );

    let texts: Vec<_> = samples.into_iter().cycle().take(33).collect();
    for (inputs, budget) in [(&texts[..], None), (&texts[..3], Some(1)), (&[], None)] {
        let out = gemma
            .embed_documents_batch(
                inputs,
                &EmbedOptions {
                    token_budget: budget,
                    forward_pause: Some(Duration::from_millis(1)),
                },
            )
            .unwrap();
        assert_eq!(out.len(), inputs.len());
        for (i, doc) in out.into_iter().enumerate() {
            assert_eq!(doc.chunks().len(), 1);
            unit_vector(&doc.chunks()[0]);
            let max_diff = doc.chunks()[0]
                .iter()
                .zip(&references[i % references.len()].chunks()[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0_f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "batch ownership or attention isolation drift: {max_diff}"
            );
        }
    }
    check_token_boundaries(&gemma, false, "終端TAIL");
    assert!(gemma.tokenizer.get().unwrap().is_ok());
    let broken = Gemma {
        model: gemma.model,
        tokenizer: OnceLock::new(),
        tokenizer_path: root.join("missing-tokenizer.json"),
        spec: gemma.spec,
    };
    assert!(broken.embed_document(&"a ".repeat(9000)).is_err());
}
