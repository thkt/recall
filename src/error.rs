use std::io;
use std::process::ExitCode;

use crate::fts_query::{MIN_TRIGRAM_TERM_CHARS, VocabLookupError};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub(crate) struct ErrorEnvelope {
    error: ErrorPayload,
}

#[derive(Debug, Serialize)]
struct ErrorPayload {
    code: ErrorCode,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    next_step: Option<String>,
    retryable: bool,
}

impl ErrorEnvelope {
    pub(crate) fn exit_code(&self) -> ExitCode {
        ExitCode::from(self.error.code as u8)
    }

    pub(crate) fn json(&self) -> String {
        serde_json::to_string(self).expect("ErrorEnvelope is always serializable")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[repr(u8)]
pub(crate) enum ErrorCode {
    UsageError = 64,
    DataError = 65,
    Internal = 70,
    IoError = 74,
    TempFailure = 75,
    Unknown = 104,
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(crate) enum RecallError {
    Usage(String),
    DataError(String),
    QuerySyntax(String),
    Internal(String),
    TempFailure(String),
}

impl RecallError {
    pub(crate) fn retryable(&self) -> bool {
        matches!(self, Self::TempFailure(_))
    }
}

pub(crate) fn error_envelope(err: &anyhow::Error) -> ErrorEnvelope {
    let typed = err.downcast_ref::<RecallError>();
    let (code, next_step) = match typed {
        Some(RecallError::Usage(_)) => (
            ErrorCode::UsageError,
            Some("See `recall --help`; if the index is missing, run `recall index` first.".into()),
        ),
        Some(RecallError::QuerySyntax(_)) => (
            ErrorCode::DataError,
            Some(format!(
                "Supported query syntax: words, \"quoted phrases\", uppercase AND / OR / NOT between terms, and parentheses for grouping. NOT needs a left term of at least {MIN_TRIGRAM_TERM_CHARS} characters."
            )),
        ),
        Some(RecallError::TempFailure(_)) => (
            ErrorCode::TempFailure,
            Some("Retry the command; the failure may be transient.".into()),
        ),
        Some(RecallError::Internal(_)) => (ErrorCode::Internal, None),
        Some(RecallError::DataError(_)) => (ErrorCode::DataError, None),
        None if err.is::<io::Error>()
            || err.is::<rusqlite::Error>()
            || err.is::<VocabLookupError>() =>
        {
            (ErrorCode::IoError, None)
        }
        None => (ErrorCode::Unknown, None),
    };
    ErrorEnvelope {
        error: ErrorPayload {
            code,
            message: typed.map_or_else(|| format!("{err:#}"), ToString::to_string),
            next_step,
            retryable: typed.is_some_and(RecallError::retryable),
        },
    }
}

#[cfg(test)]
mod tests;
