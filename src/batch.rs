#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_verify)]
const MAX_BATCH_BYTES: i64 = 8 * 1024 * 1024;

pub(crate) fn split_batch<T>(
    items: &[T],
    max_items: usize,
    size: impl Fn(&T) -> i64,
) -> (&[T], &[T]) {
    let limit = max_items.min(items.len());
    items.split_at(batch_len(limit, |i| size(&items[i])))
}

#[cfg_attr(verus_keep_ghost, verifier::loop_isolation(false))]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires forall|i: usize| i < limit ==> #[trigger] f.requires((i,)),
        forall|i: usize, v: i64| i < limit && #[trigger] f.ensures((i,), v) ==>
            v >= 0 && v == (choose|w: i64| #[trigger] f.ensures((i,), w)),
    ensures r <= limit, limit > 0 ==> r > 0,
        forall|k: nat| 2 <= k <= r ==> crate::prefix(f, k) <= MAX_BATCH_BYTES,
        r < limit ==> crate::prefix(f, (r + 1) as nat) > MAX_BATCH_BYTES,
))]
fn batch_len<F: Fn(usize) -> i64>(limit: usize, f: F) -> usize {
    let mut bytes = 0_i64;
    let mut count = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant count <= limit, bytes >= 0, bytes == crate::prefix(f, count as nat),
            forall|k: nat| 2 <= k <= count ==> crate::prefix(f, k) <= MAX_BATCH_BYTES,
        decreases limit - count,
    ))]
    while count < limit {
        let next = f(count);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(crate::prefix(f, (count + 1) as nat) == bytes + next);
        }
        bytes = bytes.saturating_add(next);
        if count > 0 && bytes > MAX_BATCH_BYTES {
            return count;
        }
        count += 1;
    }
    count
}

#[test]
fn batch_boundary_keeps_order_and_admits_an_oversized_first_item() {
    let sizes = [0, 4_194_304, 4_194_304, 0, i64::MAX, 0, 1];
    let (exact, rest) = split_batch(&sizes, 64, |n| *n);
    assert_eq!(exact, &sizes[..4]);
    let (oversized, rest) = split_batch(rest, 64, |n| *n);
    assert_eq!(oversized, [i64::MAX]);
    assert_eq!(split_batch(rest, 1, |n| *n), (&[0][..], &[1][..]));
    assert!(split_batch::<i64>(&[], 64, |n| *n).0.is_empty());
}
