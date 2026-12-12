#[path = "../src/commands/doctor/gate.rs"]
mod gate;

use gate::{Identity, IndexAccess};

#[kani::proof]
fn repairs_follow_the_seven_index_cases() {
    let case: u8 = kani::any();
    kani::assume(case <= 6);
    let fix: bool = kani::any();
    let passes: bool = kani::any();
    let index = match case {
        0 => IndexAccess::Unopenable,
        _ => IndexAccess::Opened {
            schema_current: case <= 3,
            identity: match case {
                1 | 4 => Identity::MatchesOrUnbound,
                2 | 5 => Identity::Unreadable,
                _ => Identity::Mismatch,
            },
        },
    };
    assert_eq!(index.repair_orphans(fix), fix && case == 1);
    assert_eq!(
        index.recovers_model(fix, passes),
        fix && !passes && !matches!(case, 3 | 6)
    );
}
