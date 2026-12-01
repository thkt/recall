use std::io;
use std::process::ExitCode;

use crate::fts_query::{MIN_TRIGRAM_TERM_CHARS, SanitizeError};
use crate::model::ModelDownloadError;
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    candidates: Vec<String>,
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

impl ErrorCode {
    fn retryable(self) -> bool {
        matches!(self, Self::TempFailure)
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum RecallError {
    #[error("{0}")]
    Usage(String),
    #[error("{0}")]
    DataError(String),
    #[error("{0}")]
    QuerySyntax(String),
    #[error("{0}")]
    Internal(String),
    #[error("{0}")]
    TempFailure(String),
}

impl RecallError {
    fn error_code(&self) -> ErrorCode {
        match self {
            Self::Usage(_) => ErrorCode::UsageError,
            Self::DataError(_) | Self::QuerySyntax(_) => ErrorCode::DataError,
            Self::Internal(_) => ErrorCode::Internal,
            Self::TempFailure(_) => ErrorCode::TempFailure,
        }
    }

    pub(crate) fn retryable(&self) -> bool {
        self.error_code().retryable()
    }

    fn next_step(&self) -> Option<String> {
        match self {
            Self::Usage(_) => Some(
                "See `recall --help`; if the index is missing, run `recall index` first."
                    .to_owned(),
            ),
            Self::QuerySyntax(_) => Some(format!(
                "Supported query syntax: words, \"quoted phrases\", uppercase AND / OR / NOT between terms, and parentheses for grouping. NOT needs a left term of at least {MIN_TRIGRAM_TERM_CHARS} characters."
            )),
            Self::TempFailure(_) => {
                Some("Retry the command; the failure may be transient.".to_owned())
            }
            Self::DataError(_) | Self::Internal(_) => None,
        }
    }
}

pub(crate) fn error_envelope(err: &anyhow::Error) -> ErrorEnvelope {
    let typed = err.downcast_ref::<RecallError>();
    let code = if let Some(e) = typed {
        e.error_code()
    } else if let Some(e) = err.downcast_ref::<SanitizeError>() {
        match e {
            SanitizeError::VocabLookupFailed(_) => ErrorCode::IoError,
            SanitizeError::EmptyInput | SanitizeError::NoSearchableTerms => ErrorCode::DataError,
        }
    } else if err.downcast_ref::<io::Error>().is_some()
        || err.downcast_ref::<rusqlite::Error>().is_some()
    {
        ErrorCode::IoError
    } else {
        ErrorCode::Unknown
    };
    ErrorEnvelope {
        error: ErrorPayload {
            code,
            message: typed.map_or_else(|| format!("{err:#}"), ToString::to_string),
            next_step: typed.and_then(RecallError::next_step),
            candidates: Vec::new(),
            retryable: code.retryable(),
        },
    }
}

pub(crate) fn download_error(e: &ModelDownloadError) -> RecallError {
    let msg = e.to_string();
    match e {
        ModelDownloadError::DownloadFailed(_) | ModelDownloadError::ProbeFailed(_) => {
            RecallError::TempFailure(msg)
        }
        ModelDownloadError::BackendUnavailable => RecallError::Internal(msg),
    }
}

#[cfg(test)]
mod tests;
