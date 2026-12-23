#[derive(Clone, Copy)]
pub(crate) enum Identity {
    MatchesOrUnbound,
    Unreadable,
    Mismatch,
}

#[derive(Clone, Copy)]
pub(crate) struct IndexAccess {
    pub(crate) schema_current: bool,
    pub(crate) identity: Identity,
}

impl IndexAccess {
    pub(crate) fn repair_orphans(self, fix: bool) -> bool {
        fix && self.schema_current && matches!(self.identity, Identity::MatchesOrUnbound)
    }
}

#[cfg(test)]
mod tests;
