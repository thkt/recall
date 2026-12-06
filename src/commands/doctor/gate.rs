#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Identity {
    MatchesOrUnbound,
    Unreadable,
    Mismatch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IndexAccess {
    Unopenable,
    Opened {
        schema_current: bool,
        identity: Identity,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Plan {
    pub(crate) repair_orphans: bool,
    may_recover_model: bool,
}

impl Plan {
    pub(crate) fn for_index(fix: bool, index: IndexAccess) -> Self {
        let (repair_orphans, may_recover_model) = match index {
            IndexAccess::Unopenable => (false, true),
            IndexAccess::Opened {
                schema_current,
                identity,
            } => (
                schema_current && identity == Identity::MatchesOrUnbound,
                identity != Identity::Mismatch,
            ),
        };
        Self {
            repair_orphans: fix && repair_orphans,
            may_recover_model: fix && may_recover_model,
        }
    }

    pub(crate) fn recovers_model(self, model_passes: bool) -> bool {
        self.may_recover_model && !model_passes
    }
}
