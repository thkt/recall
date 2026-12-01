use super::*;

const NOW_MS: i64 = 1_750_000_000_000;

#[test]
fn fusion_ranks_a_session_found_by_both_searches_above_sessions_found_by_one() {
    let merged = rrf_merge_sessions([("A", -2.0), ("B", -1.0)], [("B", 0.1), ("C", 0.2)]);

    assert_eq!(
        merged.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
        ["B", "A", "C"]
    );
}

#[test]
fn fusion_of_vector_hits_alone_keeps_their_rank_order() {
    let merged = rrf_merge_sessions([], [("B", 0.1), ("A", 0.2)]);

    assert_eq!(
        merged.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
        ["B", "A"]
    );
}

#[test]
fn sessions_tied_in_one_search_share_the_mean_of_the_positions_they_span() {
    let merged = rrf_merge_sessions([("x", 1.0), ("y", 2.0), ("z", 2.0), ("w", 3.0)], []);

    assert_eq!(
        merged,
        [
            ("x".to_owned(), 1.0 / 60.0),
            ("y".to_owned(), 1.0 / 61.5),
            ("z".to_owned(), 1.0 / 61.5),
            ("w".to_owned(), 1.0 / 63.0),
        ]
    );
}

#[test]
fn fusion_of_no_hits_is_empty() {
    assert!(rrf_merge_sessions([], []).is_empty());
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
