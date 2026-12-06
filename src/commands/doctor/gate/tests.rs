use super::*;
use Identity::{MatchesOrUnbound, Mismatch, Unreadable};

#[test]
fn doctor_fix_repairs_exactly_the_rows_of_the_contract_table() {
    let opened = |schema_current, identity| IndexAccess::Opened {
        schema_current,
        identity,
    };
    for (index, orphans, model) in [
        (IndexAccess::Unopenable, false, true),
        (opened(true, MatchesOrUnbound), true, true),
        (opened(true, Unreadable), false, true),
        (opened(false, MatchesOrUnbound), false, true),
        (opened(false, Unreadable), false, true),
        (opened(true, Mismatch), false, false),
        (opened(false, Mismatch), false, false),
    ] {
        for fix in [false, true] {
            let plan = Plan::for_index(fix, index);
            assert_eq!(plan.repair_orphans, fix && orphans);
            for model_passes in [false, true] {
                assert_eq!(
                    plan.recovers_model(model_passes),
                    fix && model && !model_passes
                );
            }
        }
    }
}
