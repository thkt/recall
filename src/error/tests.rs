use super::*;

#[test]
fn reported_errors_preserve_the_exit_code_message_hint_and_retry_policy() {
    use RecallError::{DataError, Internal, QuerySyntax, TempFailure, Usage};

    let parameter = "日本語\"";
    let message = format!("Invalid parameter name: {parameter}");
    let help = "See `recall --help`; if the index is missing, run `recall index` first.";
    let syntax = "Supported query syntax: words, \"quoted phrases\", uppercase AND / OR / NOT between terms, and parentheses for grouping. NOT needs a left term of at least 3 characters.";
    let retry = "Retry the command; the failure may be transient.";
    let cases: [(anyhow::Error, u8, &str, Option<&str>); 8] = [
        (Usage(message.clone()).into(), 64, "USAGE_ERROR", Some(help)),
        (
            QuerySyntax(message.clone()).into(),
            65,
            "DATA_ERROR",
            Some(syntax),
        ),
        (DataError(message.clone()).into(), 65, "DATA_ERROR", None),
        (Internal(message.clone()).into(), 70, "INTERNAL", None),
        (
            TempFailure(message.clone()).into(),
            75,
            "TEMP_FAILURE",
            Some(retry),
        ),
        (
            io::Error::other(message.clone()).into(),
            74,
            "IO_ERROR",
            None,
        ),
        (
            rusqlite::Error::InvalidParameterName(parameter.into()).into(),
            74,
            "IO_ERROR",
            None,
        ),
        (anyhow::anyhow!(message.clone()), 104, "UNKNOWN", None),
    ];
    for (error, exit, code, hint) in cases {
        let contextual = match code {
            "IO_ERROR" | "UNKNOWN" => format!("while searching: {message}"),
            _ => message.clone(),
        };
        for (report, expected) in [
            (error_envelope(&error), &message),
            (
                error_envelope(&error.context("while searching")),
                &contextual,
            ),
        ] {
            let message = serde_json::to_string(expected).unwrap();
            let hint = hint
                .map(|s| format!(",\"next_step\":{}", serde_json::to_string(s).unwrap()))
                .unwrap_or_default();
            let retryable = exit == 75;
            assert_eq!(report.exit_code(), ExitCode::from(exit));
            assert_eq!(
                report.json(),
                format!(
                    r#"{{"error":{{"code":"{code}","message":{message}{hint},"retryable":{retryable}}}}}"#
                )
            );
        }
    }
}

#[test]
fn query_sanitizer_failures_exit_by_cause() {
    let exit = |e: SanitizeError| error_envelope(&e.into()).exit_code();

    assert_eq!(
        exit(SanitizeError::VocabLookupFailed("disk".into())),
        ExitCode::from(74)
    );
    assert_eq!(exit(SanitizeError::EmptyInput), ExitCode::from(65));
    assert_eq!(exit(SanitizeError::NoSearchableTerms), ExitCode::from(65));
}

#[test]
fn a_failed_model_download_is_retryable_but_a_missing_backend_is_not() {
    let exit = |e: ModelDownloadError| error_envelope(&download_error(&e).into()).exit_code();

    assert_eq!(
        exit(ModelDownloadError::DownloadFailed("net".into())),
        ExitCode::from(75)
    );
    assert_eq!(
        exit(ModelDownloadError::ProbeFailed("corrupt".into())),
        ExitCode::from(75)
    );
    assert_eq!(
        exit(ModelDownloadError::BackendUnavailable),
        ExitCode::from(70)
    );
}

#[test]
fn a_failed_model_probe_is_reported_with_its_cause_as_plain_text() {
    assert_eq!(
        download_error(&ModelDownloadError::ProbeFailed("corrupt".into())).to_string(),
        "model probe failed: corrupt"
    );
}

#[test]
fn an_error_envelope_leaves_out_an_absent_next_step_and_empty_candidates() {
    let env = ErrorEnvelope {
        error: ErrorPayload {
            code: ErrorCode::UsageError,
            message: "A search query is required.".into(),
            next_step: None,
            candidates: vec![],
            retryable: false,
        },
    };

    assert_eq!(
        env.json(),
        r#"{"error":{"code":"USAGE_ERROR","message":"A search query is required.","retryable":false}}"#
    );
}

#[test]
fn an_error_envelope_carries_next_step_and_candidates_when_present() {
    let env = ErrorEnvelope {
        error: ErrorPayload {
            code: ErrorCode::UsageError,
            message: "Multiple sessions match 'de'.".into(),
            next_step: Some("Narrow the session ID prefix.".into()),
            candidates: vec!["deadbeef".into(), "decade01".into()],
            retryable: false,
        },
    };

    assert_eq!(
        env.json(),
        r#"{"error":{"code":"USAGE_ERROR","message":"Multiple sessions match 'de'.","next_step":"Narrow the session ID prefix.","candidates":["deadbeef","decade01"],"retryable":false}}"#
    );
}
