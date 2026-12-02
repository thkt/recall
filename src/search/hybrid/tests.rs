use super::*;

const NOW_MS: i64 = 1_750_000_000_000;

#[test]
fn fusion_adds_each_legs_reciprocal_mean_rank_and_orders_score_ties_by_session_id() {
    let text = [("a", -2.0), ("b", -1.0)];
    let vectors = [("b", 0.1), ("c", 0.2)];
    let first = 1.0 / 60.0;
    let second = 1.0 / 61.0;
    assert_eq!(rrf_merge_sessions([], []), []);
    assert_eq!(
        rrf_merge_sessions([], vectors),
        [("b", first), ("c", second)]
    );
    assert_eq!(
        rrf_merge_sessions(text, vectors),
        [("b", second + first), ("a", first), ("c", second)]
    );
    let ties = [("x", 1.0), ("z", 2.0), ("y", 2.0), ("w", 3.0)];
    assert_eq!(
        rrf_merge_sessions(ties, []),
        [
            ("x", first),
            ("y", 1.0 / 61.5),
            ("z", 1.0 / 61.5),
            ("w", 1.0 / 63.0),
        ]
    );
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
