#[path = "../src/batch.rs"]
mod batch;

#[kani::proof]
#[kani::unwind(5)]
fn split_preserves_order_and_stops_at_the_first_limit() {
    let sizes: [i64; 3] = kani::any();
    kani::assume(sizes.iter().all(|n| *n >= 0));
    let len: usize = kani::any();
    kani::assume(len <= sizes.len());
    let max_items: usize = kani::any();
    let input = &sizes[..len];
    let (head, tail) = batch::split_batch(input, max_items, |n| *n);
    let mut total = 0_i128;
    let mut expected = 0;
    for (i, size) in input.iter().enumerate() {
        total += i128::from(*size);
        if i >= max_items || (i > 0 && total > 8 * 1024 * 1024) {
            break;
        }
        expected += 1;
    }
    assert_eq!(head.len(), expected);
    assert_eq!(tail.len(), len - expected);
    assert_eq!(head.as_ptr(), input.as_ptr());
    assert_eq!(tail.as_ptr(), input[expected..].as_ptr());
}
