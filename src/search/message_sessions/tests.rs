use super::RangeOwners;
use itertools::Itertools;

#[test]
fn disjoint_ranges_give_each_rowid_its_inclusive_owner_and_any_overlap_disables_the_lookup() {
    let ranges = [
        ("wide", 1, 10),
        ("inner", 4, 5),
        ("tail", 9, 12),
        ("adjacent", 13, 14),
        ("touching", 14, 15),
        ("empty", 1, 0),
        ("single", 16, 16),
        ("duplicate-a", 18, 20),
        ("duplicate-b", 18, 20),
        ("low", i64::MIN, i64::MIN),
        ("negative", -4, -2),
        ("high", i64::MAX - 1, i64::MAX),
    ]
    .map(|(id, lo, hi)| (id.to_owned(), lo, hi));
    let rowids = (-5..=22).chain([i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX]);
    let mut disjoint_sets = 0;
    for subset in ranges.iter().cloned().powerset() {
        let overlaps = subset
            .iter()
            .tuple_combinations()
            .any(|((_, a_lo, a_hi), (_, b_lo, b_hi))| a_lo.max(b_lo) <= a_hi.min(b_hi));
        let Some(owners) = RangeOwners::disjoint(subset.clone()) else {
            assert!(overlaps, "{subset:?}");
            continue;
        };
        assert!(!overlaps, "{subset:?}");
        disjoint_sets += 1;
        for rowid in rowids.clone() {
            let expected = subset
                .iter()
                .filter(|(_, lo, hi)| *lo <= rowid && rowid <= *hi)
                .map(|(id, _, _)| id.as_str())
                .at_most_one()
                .unwrap();
            assert_eq!(owners.owner(rowid), expected, "rowid {rowid}, {subset:?}");
        }
    }
    assert_eq!(disjoint_sets, 5 * 3 * 2 * 2 * 3 * 2 * 2 * 2);
}
