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
fn query_and_model_failures_report_their_cause_and_exit_code() {
    use ModelDownloadError::{BackendUnavailable, DownloadFailed, ProbeFailed};
    use SanitizeError::{EmptyInput, NoSearchableTerms, VocabLookupFailed};

    let model = |failure| anyhow::Error::new(download_error(&failure));
    for (error, exit, message) in [
        (EmptyInput.into(), 65, "search query is empty"),
        (
            NoSearchableTerms.into(),
            65,
            "search query contains no searchable terms",
        ),
        (
            VocabLookupFailed("disk".into()).into(),
            74,
            "fts vocab lookup failed: disk",
        ),
        (
            model(DownloadFailed("net".into())),
            75,
            "model download failed: net",
        ),
        (
            model(ProbeFailed("corrupt".into())),
            75,
            "model probe failed: corrupt",
        ),
        (model(BackendUnavailable), 70, "backend unavailable"),
    ] {
        let report = error_envelope(&error);
        assert_eq!(report.exit_code(), ExitCode::from(exit));
        let json: serde_json::Value = serde_json::from_str(&report.json()).unwrap();
        assert_eq!(json["error"]["message"], message);
        assert_eq!(json["error"]["retryable"], exit == 75);
    }
}
