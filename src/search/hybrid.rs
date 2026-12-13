use std::collections::HashMap;
use std::f64::consts::LN_2;

use itertools::Itertools;

use super::{DecodedSession, SessionData};
use crate::date::MS_PER_DAY;

const RECENCY_HALF_LIFE_DAYS: f64 = 30.0;
const RECENCY_BOOST_WEIGHT: f64 = 0.2;

const MAX_RECENCY_FACTOR: f64 = 1.0 + RECENCY_BOOST_WEIGHT;

fn recency_factor(now_ms: i64, ts: Option<i64>) -> f64 {
    let Some(ts) = ts else { return 1.0 };
    let age_days = ((now_ms as f64 - ts as f64) / MS_PER_DAY as f64).max(0.0);
    1.0 + RECENCY_BOOST_WEIGHT * (-LN_2 * age_days / RECENCY_HALF_LIFE_DAYS).exp()
}

#[derive(Default)]
pub(super) struct Candidate {
    pub(super) session: Option<DecodedSession>,
    pub(super) score: f64,
    pub(super) chunk: Option<i64>,
}

pub(super) fn rrf_merge_sessions<'a, S: AsRef<str>>(
    candidates: &mut HashMap<&'a str, Candidate>,
    text: &mut [(&'a str, f64)],
    vectors: &'a [(S, i64, f64)],
    multi_word: bool,
) -> Vec<&'a str> {
    text.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    let best = text
        .first()
        .map(|hit| hit.1)
        .filter(|&rank| multi_word && !vectors.is_empty() && rank < 0.0);
    for (&(id, rank), weight) in weighted_hits(text, |hit| hit.1) {
        let strength = best.map_or(1.0, |best| (rank / best).clamp(0.0, 1.0).sqrt());
        candidates.entry(id).or_default().score += weight * strength;
    }
    let mut vector_only = Vec::new();
    for ((id, chunk, _), weight) in weighted_hits(vectors, |hit| hit.2) {
        let id = id.as_ref();
        let candidate = candidates.entry(id).or_insert_with(|| {
            vector_only.push(id);
            Candidate::default()
        });
        candidate.score += weight;
        candidate.chunk = Some(*chunk);
    }
    vector_only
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

pub(super) fn ranked_sessions(
    scores: impl Iterator<Item = (Option<DecodedSession>, f64, f64, Option<i64>)>,
    limit: usize,
    now_ms: i64,
) -> (
    impl ExactSizeIterator<Item = (SessionData, Option<i64>)>,
    bool,
) {
    let mut best_skipped: Option<f64> = None;
    let readable = scores.filter_map(|(session, score, tie_break, chunk)| {
        let bound = match session {
            Some(DecodedSession::Known(session)) => {
                let adjusted = score * recency_factor(now_ms, session.timestamp);
                return Some(((session, chunk), adjusted, tie_break));
            }
            Some(DecodedSession::UnknownSource { timestamp }) => {
                score * recency_factor(now_ms, timestamp)
            }
            None => score.max(score * MAX_RECENCY_FACTOR),
        };
        best_skipped = Some(best_skipped.map_or(bound, |best| best.max(bound)));
        None
    });
    let top = readable.k_smallest_by(limit, |(left, a, raw_a), (right, b, raw_b)| {
        b.total_cmp(a)
            .then_with(|| raw_b.total_cmp(raw_a))
            .then_with(|| left.0.session_id.cmp(&right.0.session_id))
    });
    let results_incomplete = best_skipped.is_some_and(|best| {
        top.as_slice()
            .get(limit - 1)
            .is_none_or(|(_, cut, _)| best >= *cut)
    });
    (top.map(|(session, _, _)| session), results_incomplete)
}

#[cfg(test)]
mod tests;
