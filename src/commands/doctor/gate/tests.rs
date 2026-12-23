use super::*;
use Identity::{MatchesOrUnbound, Mismatch, Unreadable};

#[test]
fn doctor_fix_repairs_exactly_the_rows_of_the_contract_table() {
    let opened = |schema_current, identity| IndexAccess {
        schema_current,
        identity,
    };
    for (index, orphans) in [
        (opened(true, MatchesOrUnbound), true),
        (opened(true, Unreadable), false),
        (opened(false, MatchesOrUnbound), false),
        (opened(false, Unreadable), false),
        (opened(true, Mismatch), false),
        (opened(false, Mismatch), false),
    ] {
        for fix in [false, true] {
            assert_eq!(index.repair_orphans(fix), fix && orphans);
        }
    }
}
