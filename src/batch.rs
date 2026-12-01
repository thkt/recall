const MAX_BATCH_BYTES: i64 = 8 * 1024 * 1024;

pub(crate) fn split_batch<T>(
    items: &[T],
    max_items: usize,
    size: impl Fn(&T) -> i64,
) -> (&[T], &[T]) {
    let mut bytes = 0_i64;
    let mut count = 0;
    for item in items.iter().take(max_items) {
        bytes = bytes.saturating_add(size(item));
        if count > 0 && bytes > MAX_BATCH_BYTES {
            break;
        }
        count += 1;
    }
    items.split_at(count)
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
