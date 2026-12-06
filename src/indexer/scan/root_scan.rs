use std::path::{Path, PathBuf};

#[derive(Debug, PartialEq)]
pub(crate) enum RootScan {
    ReadExcept(Vec<PathBuf>),
    Missing(Vec<PathBuf>),
    Incomplete,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum RootObservation {
    Missing,
    Complete,
    Unreadable,
}

#[derive(Debug, PartialEq)]
pub(crate) enum LogPresence {
    Seen,
    ConfirmedMissing,
    Unverified,
}

impl RootScan {
    pub(crate) fn advance(self, root: &Path, observation: RootObservation) -> Self {
        match (observation, self) {
            (RootObservation::Complete, Self::Missing(paths) | Self::ReadExcept(paths)) => {
                Self::ReadExcept(paths)
            }
            (RootObservation::Missing, Self::Missing(mut paths)) => {
                paths.push(root.to_path_buf());
                Self::Missing(paths)
            }
            (RootObservation::Missing, Self::ReadExcept(mut paths)) => {
                paths.push(root.to_path_buf());
                Self::ReadExcept(paths)
            }
            _ => Self::Incomplete,
        }
    }

    pub(crate) fn presence(&self, seen: bool, path: &Path) -> LogPresence {
        match self {
            _ if seen => LogPresence::Seen,
            Self::ReadExcept(missing) if !missing.iter().any(|root| path.starts_with(root)) => {
                LogPresence::ConfirmedMissing
            }
            _ => LogPresence::Unverified,
        }
    }
}

#[cfg(test)]
mod tests;
