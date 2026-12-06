#[allow(dead_code)]
mod gate {
    include!("../src/commands/doctor/gate.rs");
}
use gate::{Identity, IndexAccess, Plan};

fn any_identity() -> Identity {
    match kani::any::<u8>() % 3 {
        0 => Identity::MatchesOrUnbound,
        1 => Identity::Unreadable,
        _ => Identity::Mismatch,
    }
}

#[kani::proof]
fn doctor_fix_repairs_exactly_the_rows_of_the_contract_table() {
    let fix: bool = kani::any();
    let model_passes: bool = kani::any();
    let index = if kani::any() {
        IndexAccess::Unopenable
    } else {
        IndexAccess::Opened {
            schema_current: kani::any(),
            identity: any_identity(),
        }
    };
    let (orphans, model) = match index {
        IndexAccess::Unopenable => (false, true),
        IndexAccess::Opened {
            schema_current: true,
            identity: Identity::MatchesOrUnbound,
        } => (true, true),
        IndexAccess::Opened {
            schema_current: true,
            identity: Identity::Unreadable,
        } => (false, true),
        IndexAccess::Opened {
            schema_current: false,
            identity: Identity::MatchesOrUnbound | Identity::Unreadable,
        } => (false, true),
        IndexAccess::Opened {
            identity: Identity::Mismatch,
            ..
        } => (false, false),
    };
    let plan = Plan::for_index(fix, index);
    assert_eq!(plan.repair_orphans, fix && orphans);
    assert_eq!(plan.recovers_model(model_passes), fix && model && !model_passes);
}
