use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

#[test]
fn results_keep_the_input_order_when_earlier_inputs_take_longer() {
    for count in [0, 1, 100] {
        let inputs: Vec<u64> = (0..count).collect();
        let read = |input: &u64| {
            thread::sleep(Duration::from_micros((count - input) * 20));
            *input
        };
        let results: Vec<_> = thread::scope(|scope| read_ahead(scope, &inputs, &read).collect());
        assert_eq!(results, inputs);
    }
}

#[test]
fn readers_stop_early_when_the_consumer_gives_up_and_never_run_far_ahead() {
    let inputs = [(); 10_000];
    let started = AtomicUsize::new(0);
    let read = |(): &()| started.fetch_add(1, Ordering::Relaxed);
    let consumed = thread::scope(|scope| read_ahead(scope, &inputs, &read).take(3).count());
    assert_eq!(consumed, 3);
    let readers = available_parallelism().map_or(1, NonZeroUsize::get);
    let limit = consumed + readers * (RESULTS_PER_READER + 1);
    let started = started.into_inner();
    assert!(started <= limit, "{started} inputs read, limit {limit}");
}
