#[allow(dead_code)]
mod date {
    use std::convert::TryFrom;
    include!("../src/date.rs");
}

#[kani::proof]
fn accepted_window_includes_exactly_the_dated_matches() {
    let now: i64 = kani::any();
    let days: i64 = kani::any();
    let timestamp: i64 = kani::any();
    kani::assume(days > 0);
    let elapsed = i128::from(now) - i128::from(timestamp);
    assert_eq!(
        timestamp >= date::day_cutoff(now, days),
        elapsed <= i128::from(days) * 86_400_000
    );
}
