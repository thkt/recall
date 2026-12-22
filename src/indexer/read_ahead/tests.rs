use super::*;
use std::panic::{AssertUnwindSafe, catch_unwind};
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
fn at_most_eight_inputs_are_read_or_waiting_and_readers_stop_when_the_consumer_gives_up() {
    let inputs = [(); 10_000];
    let started = AtomicUsize::new(0);
    let read = |(): &()| started.fetch_add(1, Ordering::SeqCst);
    thread::scope(|scope| {
        let mut results = read_ahead(scope, &inputs, &read);
        for consumed in 1..=5 {
            results.next().unwrap();
            thread::sleep(Duration::from_millis(20));
            let started = started.load(Ordering::SeqCst);
            assert!(
                started <= consumed + 8,
                "{started} read, {consumed} consumed"
            );
        }
    });
    let started = started.into_inner();
    assert!(started <= 5 + 8, "{started} inputs read");
}

#[test]
fn a_slow_first_input_holds_back_later_inputs_without_changing_the_order() {
    let inputs: Vec<usize> = (0..50).collect();
    let others = AtomicUsize::new(0);
    let read = |input: &usize| {
        if *input == 0 {
            thread::sleep(Duration::from_millis(100));
            return (0, others.load(Ordering::SeqCst));
        }
        others.fetch_add(1, Ordering::SeqCst);
        (*input, 0)
    };
    let results: Vec<_> = thread::scope(|scope| read_ahead(scope, &inputs, &read).collect());
    assert!(results[0].1 <= 7, "{} later inputs were read", results[0].1);
    assert!(results.iter().map(|(input, _)| input).eq(&inputs));
}

#[test]
fn a_reader_that_panics_ends_the_run_instead_of_blocking_it() {
    let inputs: Vec<usize> = (0..50).collect();
    let read = |input: &usize| assert_ne!(*input, 3);
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        thread::scope(|scope| read_ahead(scope, &inputs, &read).count())
    }));
    assert!(outcome.is_err());
}
