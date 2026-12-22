use std::num::NonZeroUsize;
use std::sync::mpsc::{Receiver, sync_channel};
use std::thread::{Scope, available_parallelism};

const RESULTS_PER_READER: usize = 8;

pub(super) fn read_ahead<'scope, T: Sync, R: Send + 'scope>(
    scope: &'scope Scope<'scope, '_>,
    inputs: &'scope [T],
    read: &'scope (impl Fn(&T) -> R + Sync),
) -> impl Iterator<Item = R> {
    let readers = available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .min(inputs.len());
    let results: Vec<Receiver<R>> = (0..readers)
        .map(|reader| {
            let (sender, receiver) = sync_channel(RESULTS_PER_READER);
            scope.spawn(move || {
                inputs
                    .iter()
                    .skip(reader)
                    .step_by(readers)
                    .try_for_each(|input| sender.send(read(input)))
            });
            receiver
        })
        .collect();
    (0..inputs.len()).map(move |i| {
        results[i % readers]
            .recv()
            .expect("a reader sends one result for each of its inputs")
    })
}

#[cfg(test)]
mod tests;
