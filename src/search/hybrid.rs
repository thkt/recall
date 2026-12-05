use std::f64::consts::LN_2;

use std::collections::HashMap;

use crate::date::MS_PER_DAY;

pub(crate) const RECENCY_HALF_LIFE_DAYS: f64 = 30.0;
pub(crate) const RECENCY_BOOST_WEIGHT: f64 = 0.2;

pub(crate) const MAX_RECENCY_FACTOR: f64 = 1.0 + RECENCY_BOOST_WEIGHT;

pub(crate) fn recency_factor(now_ms: i64, ts: Option<i64>) -> f64 {
    let Some(ts) = ts else { return 1.0 };
    let age_days = ((now_ms as f64 - ts as f64) / MS_PER_DAY as f64).max(0.0);
    1.0 + RECENCY_BOOST_WEIGHT * (-LN_2 * age_days / RECENCY_HALF_LIFE_DAYS).exp()
}

pub(super) type FusedScores<'a> = HashMap<&'a str, (f64, Option<i64>)>;

pub(super) fn rrf_merge_sessions<'a, S: AsRef<str>>(
    text: &'a mut [(S, f64)],
    vectors: &'a [(S, i64, f64)],
) -> (FusedScores<'a>, Vec<&'a str>) {
    text.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    let mut scores = HashMap::new();
    for ((id, _), weight) in weighted_hits(text, |hit| hit.1) {
        scores.entry(id.as_ref()).or_insert((0.0, None)).0 += weight;
    }
    let mut vector_only = Vec::new();
    for ((id, chunk, _), weight) in weighted_hits(vectors, |hit| hit.2) {
        let id = id.as_ref();
        let (score, nearest) = scores.entry(id).or_insert_with(|| {
            vector_only.push(id);
            (0.0, None)
        });
        *score += weight;
        *nearest = Some(*chunk);
    }
    (scores, vector_only)
}

fn weighted_hits<T>(hits: &[T], rank: impl Fn(&T) -> f64) -> impl Iterator<Item = (&T, f64)> {
    debug_assert!(
        hits.windows(2).all(|pair| rank(&pair[0]) <= rank(&pair[1])),
        "hits must be listed best first"
    );
    let mut start = 0;
    hits.chunk_by(move |a, b| rank(a) == rank(b))
        .flat_map(move |tie| {
            let mean = start as f64 + (tie.len() - 1) as f64 / 2.0;
            start += tie.len();
            let weight = 1.0 / (60.0 + mean);
            tie.iter().map(move |hit| (hit, weight))
        })
}

#[cfg(test)]
mod tests;
