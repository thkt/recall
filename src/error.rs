use std::process::ExitCode;
use std::{fmt, io};

use crate::envelope::{CommandOutput, serialize_notes};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub(crate) struct ErrorEnvelope {
    error: ErrorPayload,
    #[serde(
        skip_serializing_if = "Vec::is_empty",
        serialize_with = "serialize_notes"
    )]
    notes: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ErrorPayload {
    code: ErrorCode,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    next_step: Option<&'static str>,
    retryable: bool,
}

impl fmt::Display for ErrorEnvelope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.error.message)
    }
}

pub(crate) fn collect_warnings(
    run: impl FnOnce(&mut Vec<String>) -> anyhow::Result<CommandOutput>,
) -> anyhow::Result<CommandOutput> {
    let mut notes = Vec::new();
    let result = run(&mut notes);
    if notes.is_empty() {
        return result;
    }
    match result {
        Ok(mut out) => {
            out.degraded = true;
            notes.append(&mut out.notes);
            out.notes = notes;
            Ok(out)
        }
        Err(error) => {
            let report = ErrorEnvelope {
                notes,
                ..error_envelope(&error)
            };
            Err(error.context(report))
        }
    }
}

impl ErrorEnvelope {
    pub(crate) fn exit_code(&self) -> ExitCode {
        ExitCode::from(self.error.code as u8)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[repr(u8)]
pub(crate) enum ErrorCode {
    UsageError = 64,
    DataError = 65,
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
    TempFailure(String),
}

pub(crate) fn error_envelope(err: &anyhow::Error) -> ErrorEnvelope {
    let typed = err.downcast_ref::<RecallError>();
    let (code, next_step) = match typed {
        Some(RecallError::Usage(_)) => (
            ErrorCode::UsageError,
            Some("See `recall --help`; if the index is missing, run `recall index` first."),
        ),
        Some(RecallError::QuerySyntax(_)) => (
            ErrorCode::DataError,
            Some(
                "Supported query syntax: words, \"quoted phrases\", uppercase AND / OR / NOT between terms, and parentheses for grouping. NOT needs a term on each side.",
            ),
        ),
        Some(RecallError::TempFailure(_)) => (
            ErrorCode::TempFailure,
            Some("Retry the command; the failure may be transient."),
        ),
        Some(RecallError::DataError(_)) => (ErrorCode::DataError, None),
        None if err.is::<io::Error>() || err.is::<rusqlite::Error>() => (ErrorCode::IoError, None),
        None => (ErrorCode::Unknown, None),
    };
    ErrorEnvelope {
        notes: Vec::new(),
        error: ErrorPayload {
            code,
            message: typed.map_or_else(|| format!("{err:#}"), ToString::to_string),
            next_step,
            retryable: matches!(typed, Some(RecallError::TempFailure(_))),
        },
    }
}

#[cfg(test)]
mod tests;
