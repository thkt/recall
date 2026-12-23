use super::*;
use crate::envelope::CommandOutput;
use crate::error::collect_warnings;

struct FailingWriter(ErrorKind);

impl Write for FailingWriter {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::from(self.0))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn json_stdout_preserves_keys_and_scalars_and_strips_all_string_values_and_notes() {
    let data = serde_json::json!({"key\u{7}": [null, false, 2, {"slug": "fix-\x1b[1mlogin\x1b[0m", "text": "回答\t\n\"引用\""}]});
    let mut info = CommandOutput::ok(serde_json::Value::Null);
    info.notes.push("a\x07".into());
    for (out, expected) in [
        (
            CommandOutput::ok(serde_json::json!({"sessions":5})),
            r#"{"data":{"sessions":5},"degraded":false,"notes":[]}"#,
        ),
        (info, r#"{"data":null,"degraded":false,"notes":["a"]}"#),
        (
            CommandOutput::with_warnings(
                data,
                vec!["first\nline".into(), "see /work/\x1b]0;PROJ\x07app".into()],
            ),
            r#"{"data":{"key\u0007":[null,false,2,{"slug":"fix-login","text":"回答 \n\"引用\""}]},"degraded":true,"notes":["first\nline","see /work/app"]}"#,
        ),
    ] {
        let mut stdout = Vec::new();
        write_success(&out, &mut stdout, Format::Json).unwrap();
        assert_eq!(stdout, format!("{expected}\n").as_bytes());
        for capacity in [expected.len() / 2, expected.len()] {
            let mut partial = vec![0; capacity];
            let error = write_success(&out, partial.as_mut_slice(), Format::Json).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::WriteZero);
            assert_eq!(partial, stdout[..capacity]);
        }
    }
}

#[test]
fn a_closed_stdout_is_ignored_but_other_write_errors_fail() {
    for failure in [ErrorKind::BrokenPipe, ErrorKind::Other] {
        let result = write_success(
            &CommandOutput::ok(serde_json::Value::Null),
            FailingWriter(failure),
            Format::Json,
        );
        assert_eq!(
            result.err().map(|e| e.kind()),
            (failure != ErrorKind::BrokenPipe).then_some(failure)
        );
    }
}

#[test]
fn error_json_starts_on_its_own_line_after_terminal_progress() {
    let mut stderr = b"progress\r\x1b[2K".to_vec();
    let failure = collect_warnings(|notes| {
        notes.push("first\x07".into());
        notes.push("second\x1b[0m".into());
        Err(anyhow::anyhow!("failure\u{9b}"))
    })
    .unwrap_err();
    let report = failure.downcast::<ErrorEnvelope>().unwrap();
    write_failure(&mut stderr, &report, true).unwrap();
    let text = String::from_utf8(stderr).unwrap();
    let line = text.lines().last().unwrap();
    assert!(!line.contains(char::is_control));
    let parsed: serde_json::Value = serde_json::from_str(line).unwrap();
    assert_eq!(parsed["notes"], serde_json::json!(["first", "second"]));
    assert_eq!(parsed["error"]["message"], "failure\u{9b}");
}

#[test]
fn index_summary_reports_committed_work_and_keeps_warnings_visible() {
    let mut out = CommandOutput::ok(serde_json::json!({
        "observations": {"seconds":{"total":3.509}, "counts":{
            "sessions_stored":33933, "files_updated_committed":127, "files_updated":128,
            "chunks_saved":549, "embeddings_reused_committed":413, "files_failed":0,
            "chunks_remaining_snapshot":0
        }},
        "failed_count":0
    }));
    let render = |out: &CommandOutput, format| {
        let mut bytes = Vec::new();
        write_success(out, &mut bytes, format).unwrap();
        String::from_utf8(bytes).unwrap()
    };
    let summary = render(&out, Format::Index);
    assert!(summary.starts_with("  ✓ Indexed in 3.51s"));
    assert!(summary.contains("33,933 stored   127 files updated"));
    assert!(summary.contains("549 saved   413 reused"));
    assert!(!summary.contains("observations"));
    assert!(!summary.contains("Pending"));
    for (field, expected) in [
        (
            "/observations/counts/chunks_remaining_snapshot",
            "1 embedding\n",
        ),
        ("/observations/counts/files_failed", "1 file   0 embeddings"),
        ("/failed_count", "0 files   1 embedding\n"),
    ] {
        let Data::Json(data) = &out.data else {
            unreachable!()
        };
        let mut data = data.clone();
        *data.pointer_mut(field).unwrap() = 1.into();
        let text = render(&CommandOutput::ok(data), Format::Index);
        assert!(text.starts_with("  ! Indexed"), "{field}");
        assert!(text.contains(expected), "{text}");
    }
    out.degraded = true;
    assert!(render(&out, Format::Index).starts_with("  ! Indexed"));
    out.degraded = false;
    out.notes.push("retry\x1b[2J later".into());
    assert!(render(&out, Format::Index).starts_with("  ! Indexed"));
    let Data::Json(data) = &mut out.data else {
        unreachable!()
    };
    data["observations"]["counts"]["chunks_remaining_snapshot"] = 7.into();
    data["observations"]["counts"]["files_failed"] = 2.into();
    data["failed_count"] = 3.into();
    let warning = render(&out, Format::Rebuild);
    assert!(warning.starts_with("  ! Rebuilt in 3.51s"));
    assert!(warning.contains("2 files   3 embeddings"));
    assert!(warning.contains("7 embeddings"));
    assert!(warning.ends_with("  ! retry later\n"));
}
