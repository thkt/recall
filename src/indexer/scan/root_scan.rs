use std::mem;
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
    pub(crate) fn advance(mut self, root: &Path, observation: RootObservation) -> Self {
        match (observation, &mut self) {
            (RootObservation::Complete, Self::Missing(paths)) => {
                Self::ReadExcept(mem::take(paths))
            }
            (RootObservation::Missing, Self::Missing(paths) | Self::ReadExcept(paths)) => {
                paths.push(root.to_path_buf());
                self
            }
            (RootObservation::Unreadable, _) => Self::Incomplete,
            _ => self,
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
