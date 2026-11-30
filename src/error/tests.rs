use super::*;
use crate::test_support::reported;

#[test]
fn a_usage_error_exits_64_and_points_at_the_help() {
    assert_eq!(
        reported(&RecallError::Usage("A search query is required.".into()).into()),
        (
            ExitCode::from(64),
            r#"{"error":{"code":"USAGE_ERROR","message":"A search query is required.","next_step":"See `recall --help`; if the index is missing, run `recall index` first.","retryable":false}}"#.to_owned()
        )
    );
}

#[test]
fn a_query_syntax_error_exits_65_and_lists_the_supported_query_syntax() {
    assert_eq!(
        reported(&RecallError::QuerySyntax("unparseable query".into()).into()),
        (
            ExitCode::from(65),
            r#"{"error":{"code":"DATA_ERROR","message":"unparseable query","next_step":"Supported query syntax: words, \"quoted phrases\", uppercase AND / OR / NOT between terms, and parentheses for grouping. NOT needs a left term of at least 3 characters.","retryable":false}}"#.to_owned()
        )
    );
}

#[test]
fn a_data_error_that_is_not_about_the_query_carries_no_query_hint() {
    let unfinished_index = RecallError::DataError(
        "this index was not fully created; run `recall index` to finish it".into(),
    );
    let missing_scanned_files = RecallError::DataError(
        "`--file` needs the scanned-files index; run `recall index` once to record it.".into(),
    );

    assert_eq!(
        [unfinished_index, missing_scanned_files].map(|e| reported(&e.into())),
        [
            (
                ExitCode::from(65),
                r#"{"error":{"code":"DATA_ERROR","message":"this index was not fully created; run `recall index` to finish it","retryable":false}}"#.to_owned()
            ),
            (
                ExitCode::from(65),
                r#"{"error":{"code":"DATA_ERROR","message":"`--file` needs the scanned-files index; run `recall index` once to record it.","retryable":false}}"#.to_owned()
            ),
        ]
    );
}

#[test]
fn an_unreadable_index_exits_65_without_a_query_hint() {
    assert_eq!(
        reported(&RecallError::DatabaseRead("this index was not fully created".into()).into()),
        (
            ExitCode::from(65),
            r#"{"error":{"code":"DATA_ERROR","message":"this index was not fully created","retryable":false}}"#.to_owned()
        )
    );
}

#[test]
fn an_internal_fault_exits_70_and_is_not_retryable() {
    assert_eq!(
        reported(&RecallError::Internal("backend unavailable".into()).into()),
        (
            ExitCode::from(70),
            r#"{"error":{"code":"INTERNAL","message":"backend unavailable","retryable":false}}"#
                .to_owned()
        )
    );
}

#[test]
fn a_transient_failure_exits_75_and_invites_a_retry() {
    assert_eq!(
        reported(&RecallError::TempFailure("embedding model probe failed".into()).into()),
        (
            ExitCode::from(75),
            r#"{"error":{"code":"TEMP_FAILURE","message":"embedding model probe failed","next_step":"Retry the command; the failure may be transient.","retryable":true}}"#.to_owned()
        )
    );
}

#[test]
fn context_added_on_the_way_up_keeps_the_original_route_and_message() {
    let err = anyhow::Error::new(RecallError::Usage("no query".into())).context("while searching");

    assert_eq!(
        reported(&err),
        (
            ExitCode::from(64),
            r#"{"error":{"code":"USAGE_ERROR","message":"no query","next_step":"See `recall --help`; if the index is missing, run `recall index` first.","retryable":false}}"#.to_owned()
        )
    );
}

#[test]
fn an_io_failure_exits_74() {
    assert_eq!(
        reported(&io::Error::other("disk failure").into()),
        (
            ExitCode::from(74),
            r#"{"error":{"code":"IO_ERROR","message":"disk failure","retryable":false}}"#
                .to_owned()
        )
    );
}

#[test]
fn an_unclassified_error_exits_104() {
    assert_eq!(
        reported(&anyhow::anyhow!("something unclassified")),
        (
            ExitCode::from(104),
            r#"{"error":{"code":"UNKNOWN","message":"something unclassified","retryable":false}}"#
                .to_owned()
        )
    );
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
