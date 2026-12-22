use std::collections::VecDeque;
use std::iter;
use std::num::NonZeroUsize;
use std::sync::mpsc::{SyncSender, channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::{Scope, available_parallelism};

const MAX_UNCONSUMED: usize = 8;

pub(super) fn read_ahead<'scope, T: Sync, R: Send + 'scope>(
    scope: &'scope Scope<'scope, '_>,
    inputs: &'scope [T],
    read: &'scope (impl Fn(&T) -> R + Sync),
) -> impl Iterator<Item = R> {
    let (jobs, queue) = channel::<(&'scope T, SyncSender<R>)>();
    let queue = Arc::new(Mutex::new(queue));
    let readers = available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .min(inputs.len())
        .min(MAX_UNCONSUMED);
    for _ in 0..readers {
        let queue = Arc::clone(&queue);
        scope.spawn(move || {
            iter::from_fn(|| queue.lock().unwrap().recv().ok())
                .try_for_each(|(input, result)| result.send(read(input)))
        });
    }
    drop(queue);
    let mut inputs = inputs.iter();
    let mut unconsumed = VecDeque::new();
    iter::from_fn(move || {
        while unconsumed.len() < MAX_UNCONSUMED
            && let Some(input) = inputs.next()
        {
            let (result, receiver) = sync_channel(1);
            let _ = jobs.send((input, result));
            unconsumed.push_back(receiver);
        }
        unconsumed.pop_front().map(|receiver| {
            receiver
                .recv()
                .expect("a reader sends one result for each of its inputs")
        })
    })
}

#[cfg(test)]
mod tests;
