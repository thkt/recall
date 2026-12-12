#[derive(Clone, Copy)]
pub(crate) enum Identity {
    MatchesOrUnbound,
    Unreadable,
    Mismatch,
}

#[derive(Clone, Copy)]
pub(crate) enum IndexAccess {
    Unopenable,
    Opened {
        schema_current: bool,
        identity: Identity,
    },
}

impl IndexAccess {
    pub(crate) fn repair_orphans(self, fix: bool) -> bool {
        fix && matches!(
            self,
            Self::Opened {
                schema_current: true,
                identity: Identity::MatchesOrUnbound
            }
        )
    }

    pub(crate) fn recovers_model(self, fix: bool, model_passes: bool) -> bool {
        fix && !model_passes
            && !matches!(
                self,
                Self::Opened {
                    identity: Identity::Mismatch,
                    ..
                }
            )
    }
}

#[cfg(test)]
mod tests;
