use super::*;
use RootObservation::{Complete, Missing as Absent, Unreadable};

fn paths(names: &[&str]) -> Vec<PathBuf> {
    names.iter().map(PathBuf::from).collect()
}

#[test]
fn every_state_and_root_observation_moves_the_scan_as_the_contract_diagram_shows() {
    let missing = || RootScan::Missing(paths(&["/a"]));
    let read = || RootScan::ReadExcept(paths(&["/a"]));
    for (state, observation, expected) in [
        (missing(), Absent, RootScan::Missing(paths(&["/a", "/r"]))),
        (missing(), Complete, read()),
        (missing(), Unreadable, RootScan::Incomplete),
        (read(), Absent, RootScan::ReadExcept(paths(&["/a", "/r"]))),
        (read(), Complete, read()),
        (read(), Unreadable, RootScan::Incomplete),
        (RootScan::Incomplete, Absent, RootScan::Incomplete),
        (RootScan::Incomplete, Complete, RootScan::Incomplete),
        (RootScan::Incomplete, Unreadable, RootScan::Incomplete),
    ] {
        let label = format!("{state:?} {observation:?}");
        assert_eq!(
            state.advance(Path::new("/r"), observation),
            expected,
            "{label}"
        );
    }
}

#[test]
fn only_an_unseen_path_outside_every_missing_root_of_a_read_scan_is_confirmed_missing() {
    use LogPresence::{ConfirmedMissing, Seen, Unverified};
    let under = Path::new("/gone/s.jsonl");
    let outside = Path::new("/kept/s.jsonl");
    for (state, seen_under, unseen_under, seen_outside, unseen_outside) in [
        (
            RootScan::Missing(paths(&["/gone"])),
            Seen,
            Unverified,
            Seen,
            Unverified,
        ),
        (
            RootScan::ReadExcept(paths(&["/gone"])),
            Seen,
            Unverified,
            Seen,
            ConfirmedMissing,
        ),
        (RootScan::Incomplete, Seen, Unverified, Seen, Unverified),
    ] {
        let label = format!("{state:?}");
        assert_eq!(state.presence(true, under), seen_under, "{label}");
        assert_eq!(state.presence(false, under), unseen_under, "{label}");
        assert_eq!(state.presence(true, outside), seen_outside, "{label}");
        assert_eq!(state.presence(false, outside), unseen_outside, "{label}");
    }
}
