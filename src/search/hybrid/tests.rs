use super::*;
use crate::parser::Source;
use itertools::Itertools;

const NOW_MS: i64 = 1_750_000_000_000;

#[test]
fn fusion_adds_each_legs_reciprocal_mean_rank_independent_of_input_order() {
    let text = [("x", -3.0), ("z", -2.0), ("y", -2.0), ("w", -1.0)];
    let vectors = [("y", 19, 0.1), ("v", 7, 0.2), ("x", 1, 0.2)];
    let vector_legs = (0..=vectors.len())
        .flat_map(|n| vectors.into_iter().permutations(n))
        .filter(|leg| leg.iter().is_sorted_by_key(|hit| hit.2));
    for vectors in vector_legs {
        let nearest: Vec<_> = vectors.iter().map(|&(id, _, d)| (id, d)).collect();
        for n in 0..=text.len() {
            for mut text in text.into_iter().permutations(n) {
                let mut expected: HashMap<_, f64> = HashMap::new();
                for leg in [text.as_slice(), nearest.as_slice()] {
                    for &(id, value) in leg {
                        let first = leg.iter().filter(|hit| hit.1 < value).count();
                        let last = leg.iter().filter(|hit| hit.1 <= value).count() - 1;
                        *expected.entry(id).or_default() +=
                            1.0 / (60.0 + (first + last) as f64 / 2.0);
                    }
                }
                let expected_vector_only = vectors
                    .iter()
                    .map(|v| v.0)
                    .filter(|id| !text.iter().any(|hit| hit.0 == *id))
                    .collect_vec();
                let (actual, vector_only) = rrf_merge_sessions(&mut text, &vectors);
                assert_eq!(vector_only, expected_vector_only);
                assert_eq!(actual.len(), expected.len());
                for (id, score) in expected {
                    let chunk = vectors.iter().find(|hit| hit.0 == id).map(|hit| hit.1);
                    assert_eq!(actual[id], (score, chunk));
                }
            }
        }
    }
}

#[test]
fn recency_uses_a_thirty_day_half_life_and_caps_future_timestamps() {
    for (ts, expected) in [
        (None, 1.0),
        (Some(NOW_MS - 30 * MS_PER_DAY), 1.1),
        (Some(NOW_MS), MAX_RECENCY_FACTOR),
        (Some(NOW_MS + MS_PER_DAY), MAX_RECENCY_FACTOR),
    ] {
        assert_eq!(recency_factor(NOW_MS, ts), expected, "{ts:?}");
    }
    assert!(1.1 * recency_factor(NOW_MS, Some(NOW_MS - 365 * MS_PER_DAY)) < MAX_RECENCY_FACTOR);
}

fn known(id: &str, timestamp: Option<i64>) -> (Rc<str>, DecodedSession) {
    (
        Rc::from(id),
        DecodedSession::Known(SessionData {
            session_id: id.into(),
            source: Source::Claude,
            project: String::new(),
            slug: String::new(),
            file_path: String::new(),
            timestamp,
        }),
    )
}

#[test]
fn equal_adjusted_scores_prefer_raw_score_then_session_id_and_keep_the_chunk() {
    let scores = [
        ("a", 1.0, 1.0, Some(1)),
        ("c", 1.2, 1.2, Some(3)),
        ("b", 1.2, 1.2, Some(2)),
    ];
    let candidates = HashMap::from([known("a", Some(NOW_MS)), known("b", None), known("c", None)]);
    let (top, incomplete) = ranked_sessions(scores.into_iter(), candidates, 2, NOW_MS);
    assert!(!incomplete);
    assert_eq!(
        top.map(|(s, chunk)| (s.session_id, chunk)).collect_vec(),
        [("b".to_owned(), Some(2)), ("c".to_owned(), Some(3))]
    );
}

#[test]
fn skipped_scores_use_the_known_timestamp_or_the_best_possible_boost_at_the_cutoff() {
    for (score, timestamp, limit, expected) in [
        (1.0, None, 1, true),
        (0.99, None, 1, false),
        (0.99, None, 2, true),
        (1.0, Some(None), 1, false),
        (1.0, Some(Some(NOW_MS)), 1, true),
    ] {
        let mut candidates = HashMap::from([known("visible", None)]);
        if let Some(timestamp) = timestamp {
            candidates.insert(
                Rc::from("skipped"),
                DecodedSession::UnknownSource { timestamp },
            );
        }
        let scores = [("visible", 1.2, 0.0, None), ("skipped", score, 0.0, None)];
        let (top, incomplete) = ranked_sessions(scores.into_iter(), candidates, limit, NOW_MS);
        assert_eq!(top.map(|(s, _)| s.session_id).collect_vec(), ["visible"]);
        assert_eq!(incomplete, expected, "{score} {timestamp:?} {limit}");
    }
}
