#[allow(dead_code)]
mod root_scan {
    include!("../src/indexer/scan/root_scan.rs");
}
use root_scan::{LogPresence, RootObservation, RootScan};

fn any_observation() -> RootObservation {
    match kani::any::<u8>() % 4 {
        0 => RootObservation::Missing,
        1 => RootObservation::Complete,
        2 => RootObservation::UnreadableDirectory,
        _ => RootObservation::InspectionFailure,
    }
}

fn any_scan(paths: Vec<u8>) -> RootScan<u8> {
    match kani::any::<u8>() % 3 {
        0 => RootScan::Missing(paths),
        1 => RootScan::ReadExcept(paths),
        _ => RootScan::Incomplete,
    }
}

fn any_paths() -> Vec<u8> {
    let len: usize = kani::any();
    kani::assume(len <= 2);
    (0..len).map(|_| kani::any()).collect()
}

fn lean_advance(state: RootScan<u8>, root: u8, observation: RootObservation) -> RootScan<u8> {
    match (observation, state) {
        (RootObservation::Complete, RootScan::Missing(ps)) => RootScan::ReadExcept(ps),
        (RootObservation::Complete, RootScan::ReadExcept(ps)) => RootScan::ReadExcept(ps),
        (RootObservation::Missing, RootScan::Missing(ps)) => {
            RootScan::Missing([ps, vec![root]].concat())
        }
        (RootObservation::Missing, RootScan::ReadExcept(ps)) => {
            RootScan::ReadExcept([ps, vec![root]].concat())
        }
        _ => RootScan::Incomplete,
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn each_root_moves_the_scan_as_the_lean_model_does() {
    let state = any_scan(any_paths());
    let root: u8 = kani::any();
    let observation = any_observation();
    assert_eq!(
        state.clone().advance(root, observation),
        lean_advance(state, root, observation)
    );
}

#[kani::proof]
#[kani::unwind(4)]
fn only_an_unseen_path_outside_every_missing_root_of_a_read_scan_is_confirmed_missing() {
    let paths = any_paths();
    let state = any_scan(paths.clone());
    let seen: bool = kani::any();
    let under: u8 = kani::any();
    let under_missing_root = paths.contains(&under);
    let expected = match (&state, seen, under_missing_root) {
        (_, true, _) => LogPresence::Seen,
        (RootScan::ReadExcept(_), false, false) => LogPresence::ConfirmedMissing,
        _ => LogPresence::Unverified,
    };
    assert_eq!(state.presence(seen, |root| *root == under), expected);
}
