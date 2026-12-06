use super::RangeOwners;
use itertools::Itertools;

#[test]
fn disjoint_ranges_give_each_rowid_its_inclusive_owner_and_any_overlap_disables_the_lookup() {
    let chain = [
        ("low", i64::MIN, i64::MIN),
        ("negative", -4, -2),
        ("wide", 1, 10),
        ("adjacent", 13, 14),
        ("single", 16, 16),
        ("high", i64::MAX - 1, i64::MAX),
    ];
    let sets: [&[(&str, i64, i64)]; 8] = [
        &[],
        &chain,
        &[("empty", 1, 0), ("wide", 1, 10)],
        &[("wide", 1, 10), ("empty", 1, 0)],
        &[("wide", 1, 10), ("inner", 4, 5)],
        &[("wide", 1, 10), ("tail", 9, 12)],
        &[("adjacent", 13, 14), ("touching", 14, 15)],
        &[("duplicate-a", 18, 20), ("duplicate-b", 18, 20)],
    ];
    let rowids = (-5..=22).chain([i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX]);
    for set in sets {
        let ranges = set
            .iter()
            .map(|&(id, lo, hi)| (id.to_owned(), lo, hi))
            .collect_vec();
        let overlaps = set
            .iter()
            .tuple_combinations()
            .any(|((_, a_lo, a_hi), (_, b_lo, b_hi))| a_lo.max(b_lo) <= a_hi.min(b_hi));
        let owners = RangeOwners::disjoint(ranges);
        assert_eq!(owners.is_none(), overlaps, "{set:?}");
        let Some(owners) = owners else { continue };
        for rowid in rowids.clone() {
            let expected = set
                .iter()
                .filter(|(_, lo, hi)| *lo <= rowid && rowid <= *hi)
                .map(|(id, _, _)| *id)
                .at_most_one()
                .unwrap();
            assert_eq!(owners.owner(rowid), expected, "rowid {rowid}, {set:?}");
        }
    }
}
