use super::RangeOwners;

#[test]
fn rowid_lookup_returns_exactly_the_sole_inclusive_range_owner() {
    let ranges = [
        ("wide", 1, 10),
        ("inner", 4, 5),
        ("tail", 9, 12),
        ("adjacent", 13, 14),
        ("empty", 1, 0),
        ("single", 16, 16),
        ("duplicate-a", 18, 20),
        ("duplicate-b", 18, 20),
        ("same-id", 21, 24),
        ("same-id", 22, 25),
        ("low", i64::MIN, i64::MIN),
        ("negative", -4, -2),
        ("high", i64::MAX - 1, i64::MAX),
    ];
    let owners = RangeOwners::from_ranges(
        ranges
            .iter()
            .map(|&(id, lo, hi)| (id.to_owned(), lo, hi))
            .collect(),
    );

    for rowid in (-5..=26).chain([i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX]) {
        let matches: Vec<_> = ranges
            .iter()
            .filter(|&&(_, lo, hi)| (lo..=hi).contains(&rowid))
            .map(|&(id, _, _)| id)
            .collect();
        let expected = match matches.as_slice() {
            [id] => Some(*id),
            _ => None,
        };
        assert_eq!(owners.sole_owner(rowid), expected, "rowid {rowid}");
    }
}
