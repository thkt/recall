use super::*;

#[test]
fn reported_errors_preserve_the_exit_code_message_hint_and_retry_policy() {
    use crate::model::verify_download;
    use RecallError::{DataError, Internal, QuerySyntax, TempFailure, Usage};

    let usage = (
        64,
        "USAGE_ERROR",
        Some("See `recall --help`; if the index is missing, run `recall index` first."),
    );
    let data = (65, "DATA_ERROR", None);
    let syntax = (
        65,
        "DATA_ERROR",
        Some(
            "Supported query syntax: words, \"quoted phrases\", uppercase AND / OR / NOT between terms, and parentheses for grouping. NOT needs a left term of at least 3 characters.",
        ),
    );
    let retry = (
        75,
        "TEMP_FAILURE",
        Some("Retry the command; the failure may be transient."),
    );
    let internal = (70, "INTERNAL", None);
    let io = (74, "IO_ERROR", None);
    let unknown = (104, "UNKNOWN", None);

    let msg = "日本語\"";
    assert!(verify_download(Ok(()), || Ok(true)).is_ok());
    let typed = [
        (Usage(msg.into()), msg, usage),
        (QuerySyntax(msg.into()), msg, syntax),
        (DataError(msg.into()), msg, data),
        (Internal(msg.into()), msg, internal),
        (TempFailure(msg.into()), msg, retry),
        (
            verify_download(Err(anyhow::anyhow!("net")), || {
                panic!("probe after failed download")
            })
            .unwrap_err(),
            "model download failed: net",
            retry,
        ),
        (
            verify_download(Ok(()), || Err(anyhow::anyhow!("corrupt"))).unwrap_err(),
            "model probe failed: corrupt",
            retry,
        ),
        (
            verify_download(Ok(()), || Ok(false)).unwrap_err(),
            "backend unavailable",
            internal,
        ),
    ];
    let other: [(anyhow::Error, &str, _); 4] = [
        (io::Error::other(msg).into(), msg, io),
        (
            rusqlite::Error::InvalidParameterName(msg.into()).into(),
            "Invalid parameter name: 日本語\"",
            io,
        ),
        (anyhow::anyhow!(msg), msg, unknown),
        (
            VocabLookupError(rusqlite::Error::InvalidQuery).into(),
            "fts vocab lookup failed: Query is not read-only",
            io,
        ),
    ];
    let check = |error: anyhow::Error,
                 message: &str,
                 (exit, code, hint): (u8, &str, Option<&str>),
                 prefix: &str| {
        let bare = error_envelope(&error);
        let contextual = error_envelope(&error.context("while searching"));
        for (report, prefix) in [(bare, ""), (contextual, prefix)] {
            let message = serde_json::to_string(&format!("{prefix}{message}")).unwrap();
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
    };
    for (error, message, policy) in typed {
        check(error.into(), message, policy, "");
    }
    for (error, message, policy) in other {
        check(error, message, policy, "while searching: ");
    }
}
