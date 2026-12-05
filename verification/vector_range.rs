#[allow(dead_code)]
mod vector_range {
    use std::convert::TryFrom;
    include!("../src/db/vector_range.rs");
}

#[kani::proof]
fn cardinality_matches_wider_arithmetic() {
    let lo: i64 = kani::any();
    let hi: i64 = kani::any();
    let count: usize = kani::any();
    let width = i128::from(hi) - i128::from(lo) + 1;
    use std::convert::TryFrom;
    let prior_length = hi
        .checked_sub(lo)
        .and_then(|span| span.checked_add(1))
        .and_then(|len| usize::try_from(len).ok());
    let expected = width <= i128::from(i64::MAX) && width == count as i128;
    assert_eq!(prior_length == Some(count), expected);
    assert_eq!(vector_range::is_contiguous_range(lo, hi, count), expected);
}
