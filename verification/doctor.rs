#[path = "../src/commands/doctor/gate.rs"]
mod gate;

use gate::{Identity, IndexAccess};

#[kani::proof]
fn repairs_follow_the_six_open_index_cases() {
    let case: u8 = kani::any();
    kani::assume((1..=6).contains(&case));
    let fix: bool = kani::any();
    let index = IndexAccess {
        schema_current: case <= 3,
        identity: match case {
            1 | 4 => Identity::MatchesOrUnbound,
            2 | 5 => Identity::Unreadable,
            _ => Identity::Mismatch,
        },
    };
    assert_eq!(index.repair_orphans(fix), fix && case == 1);
}
