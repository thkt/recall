#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RootScan<P> {
    ReadExcept(Vec<P>),
    Missing(Vec<P>),
    Incomplete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RootObservation {
    Missing,
    Complete,
    UnreadableDirectory,
    InspectionFailure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LogPresence {
    Seen,
    ConfirmedMissing,
    Unverified,
}

impl<P> RootScan<P> {
    pub(crate) fn advance(self, root: P, observation: RootObservation) -> Self {
        match (observation, self) {
            (RootObservation::Complete, Self::Missing(paths) | Self::ReadExcept(paths)) => {
                Self::ReadExcept(paths)
            }
            (RootObservation::Missing, Self::Missing(mut paths)) => {
                paths.push(root);
                Self::Missing(paths)
            }
            (RootObservation::Missing, Self::ReadExcept(mut paths)) => {
                paths.push(root);
                Self::ReadExcept(paths)
            }
            _ => Self::Incomplete,
        }
    }

    pub(crate) fn presence(&self, seen: bool, under: impl Fn(&P) -> bool) -> LogPresence {
        match self {
            _ if seen => LogPresence::Seen,
            Self::ReadExcept(missing) if !missing.iter().any(under) => {
                LogPresence::ConfirmedMissing
            }
            _ => LogPresence::Unverified,
        }
    }
}
