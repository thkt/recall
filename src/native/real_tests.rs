use super::public_tests::{check_token_boundaries, verified_model};
use super::*;
use serde_json::Value;
use std::{
    collections::HashMap,
    env, fs,
    io::{BufRead, BufReader},
};

fn json_lines(path: impl AsRef<Path>) -> impl Iterator<Item = Value> {
    BufReader::new(fs::File::open(path).unwrap())
        .lines()
        .map(|line| serde_json::from_str(&line.unwrap()).unwrap())
}

fn report(result: &Value, destination: &str) {
    println!("{result}");
    if let Some(path) = env::var_os(destination) {
        fs::write(path, serde_json::to_vec_pretty(result).unwrap()).unwrap();
    }
}

#[test]
#[ignore = "requires explicitly provided, verified public Gemma artifacts and the frozen independent vectors"]
fn real_model_boundaries_coverage_and_frozen_query_parity() {
    let (gemma, _) = verified_model();
    let checks = check_token_boundaries(&gemma, true, "終端確認TAIL");
    let input = env::var_os("RECALL_GEMMA_TEST_QUERIES").expect("frozen independent query input");
    let vectors =
        env::var_os("RECALL_GEMMA_TEST_VECTORS").expect("frozen independent query vectors");
    let reference: HashMap<String, Value> = json_lines(vectors)
        .map(|row| (row["id"].as_str().unwrap().to_owned(), row))
        .collect();
    let mut count = 0;
    let mut max_error = 0_f64;
    for q in json_lines(input) {
        let id = q["id"].as_str().unwrap();
        let text = q["text"].as_str().unwrap();
        let actual = gemma.embed_query(text).unwrap();
        let expected = reference[id]["vectors"][0].as_array().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            let difference = (f64::from(*a) - b.as_f64().unwrap()).abs();
            assert!(
                difference < 1e-5,
                "embedding contract drift for {id}: {difference}"
            );
            max_error = max_error.max(difference);
        }
        count += 1;
    }
    assert_eq!(count, 146);
    let result = serde_json::json!({"status":"complete","query_vectors_compared":count,"max_component_difference":max_error,"checks":checks});
    report(&result, "RECALL_GEMMA_TEST_REPORT");
}

#[test]
#[ignore = "requires the owned full-index copy and the frozen 286-request evaluation artifacts"]
fn frozen_full_index_search_contract_parity() {
    use crate::{
        db,
        parser::Source,
        search::{self, CurrentSession, SearchOptions},
        test_support::QueryEmbedder,
    };
    let fixture =
        env::var_os("RECALL_GEMMA_TEST_FULL_FIXTURE").expect("owned frozen evaluation directory");
    let fixture = Path::new(&fixture);
    let db_path = env::var_os("RECALL_GEMMA_TEST_DB").expect("explicit independent database copy");
    let (conn, _) = db::open_db_readonly(Path::new(&db_path)).unwrap();
    let vectors: HashMap<String, Vec<f32>> = json_lines(fixture.join("gemma.query-vectors.jsonl"))
        .map(|row| {
            (
                row["id"].as_str().unwrap().to_owned(),
                serde_json::from_value(row["vectors"][0].clone()).unwrap(),
            )
        })
        .collect();
    let expected: HashMap<_, _> = json_lines(fixture.join("gemma.quality-results.jsonl"))
        .map(|row| {
            (
                (
                    row["id"].as_str().unwrap().to_owned(),
                    row["mode"].as_str().unwrap().to_owned(),
                ),
                row,
            )
        })
        .collect();
    let mut count = 0;
    let mut hits = 0;
    for q in json_lines(fixture.join("queries.jsonl")) {
        let id = q["id"].as_str().unwrap();
        let o = &q["options"];
        let string = |k: &str| o[k].as_str().map(str::to_owned);
        let current = if let Some(id) = o["current"]["exclude"].as_str() {
            CurrentSession::Exclude(id.to_owned())
        } else if let Some(id) = o["current"]["only"].as_str() {
            CurrentSession::Only(id.to_owned())
        } else {
            CurrentSession::Ignore
        };
        let opts = SearchOptions {
            project: string("project"),
            source: o["source"].as_str().and_then(Source::from_db),
            days: o["days"].as_i64(),
            file: string("file"),
            limit: o["limit"]
                .as_u64()
                .map(|x| usize::try_from(x).unwrap())
                .unwrap_or(10),
            current,
            include_automated: o["include_automated"].as_bool().unwrap_or(false),
            now_ms: Some(o["now_ms"].as_i64().unwrap_or(1790042494323)),
        };
        let vector = &vectors[id];
        let embedder = QueryEmbedder(|_: &str| Ok(vector.clone()));
        for mode in ["fts", "hybrid"] {
            let model = if mode == "hybrid" {
                Some(&embedder as &dyn Embed)
            } else {
                None
            };
            let actual =
                search::search_with_embedder(&conn, q["text"].as_str(), &opts, model).unwrap();
            assert!(
                !actual.vec_degraded && !actual.results_incomplete,
                "id={id}, mode={mode}"
            );
            let result:Vec<Value>=actual.results.iter().enumerate().map(|(rank,r)|serde_json::json!({"session_id":r.session.session_id,"chunk_id":r.chunk_id,"excerpt":r.excerpt,"rank":rank+1})).collect();
            let reference = &expected[&(id.to_owned(), mode.to_owned())]["results"];
            assert_eq!(
                &serde_json::to_value(&result).unwrap(),
                reference,
                "full-index contract drift: {id} {mode}"
            );
            count += 1;
            hits += result.len();
        }
    }
    assert_eq!(count, 572);
    let result = serde_json::json!({"status":"complete","requests":286,"FTS_hybrid_rows_compared":count,"ranked_hits_compared":hits,"all_session_chunk_excerpt_equal":true,"queries_use_frozen_vectors":"native encoder parity tested separately"});
    report(&result, "RECALL_GEMMA_TEST_SEARCH_REPORT");
}

#[test]
#[ignore = "compare verified baseline and patched builds with verification/check-backend"]
fn backend_patch_fingerprint() {
    use sha2::{Digest, Sha256};
    let (gemma, _) = verified_model();
    let mut fingerprint = Sha256::new();
    let texts = ["", "A database rollback.", "検索🙂 e\u{301}\n"];
    {
        let guard = gemma.locked_model().unwrap();
        let model = guard.borrow_owner();
        for (token, piece) in model.tokens(true) {
            fingerprint.update(token.0.to_le_bytes());
            fingerprint.update(piece.len().to_le_bytes());
            fingerprint.update(piece);
        }
        for text in texts {
            let tokens = gemma.query_tokens(model, text).unwrap();
            fingerprint.update(tokens.len().to_le_bytes());
            for token in tokens {
                fingerprint.update(token.0.to_le_bytes());
            }
        }
    }
    for text in texts {
        let vector = gemma.embed_query(text).unwrap();
        assert_eq!(vector.len(), EMBEDDING_DIMS);
        for component in vector {
            fingerprint.update(component.to_le_bytes());
        }
    }
    fs::write(
        env::var_os("RECALL_PATCH_FINGERPRINT").unwrap(),
        fingerprint.finalize(),
    )
    .unwrap();
}
