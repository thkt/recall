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
        ExitCode::from(self.error.code.code())
    }

    pub(crate) fn json(&self) -> String {
        serde_json::to_string(self).expect("ErrorEnvelope is always serializable")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub(crate) enum ErrorCode {
    UsageError,
    DataError,
    Internal,
    IoError,
    TempFailure,
    Unknown,
}

impl ErrorCode {
    fn retryable(self) -> bool {
        matches!(self, Self::TempFailure)
    }

    pub(crate) fn code(self) -> u8 {
        match self {
            Self::UsageError => 64,
            Self::DataError => 65,
            Self::Internal => 70,
            Self::IoError => 74,
            Self::TempFailure => 75,
            Self::Unknown => 104,
        }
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
    DatabaseRead(String),
    #[error("{0}")]
    Internal(String),
    #[error("{0}")]
    TempFailure(String),
}

impl RecallError {
    pub(crate) fn error_code(&self) -> ErrorCode {
        match self {
            Self::Usage(_) => ErrorCode::UsageError,
            Self::DataError(_) | Self::QuerySyntax(_) | Self::DatabaseRead(_) => {
                ErrorCode::DataError
            }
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
            Self::DataError(_) | Self::Internal(_) | Self::DatabaseRead(_) => None,
        }
    }
}

pub(crate) fn error_envelope(err: &anyhow::Error) -> ErrorEnvelope {
    let typed = err.downcast_ref::<RecallError>();
    let code = classify(err);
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

fn classify(err: &anyhow::Error) -> ErrorCode {
    if let Some(e) = err.downcast_ref::<RecallError>() {
        return e.error_code();
    }
    if let Some(e) = err.downcast_ref::<SanitizeError>() {
        return match e {
            SanitizeError::VocabLookupFailed(_) => ErrorCode::IoError,
            SanitizeError::EmptyInput | SanitizeError::NoSearchableTerms => ErrorCode::DataError,
        };
    }
    if err.downcast_ref::<io::Error>().is_some() || err.downcast_ref::<rusqlite::Error>().is_some()
    {
        return ErrorCode::IoError;
    }
    ErrorCode::Unknown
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
