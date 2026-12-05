use super::*;
use crate::envelope::Note;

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
fn text_output_preserves_trailing_newlines_and_emits_only_pending_notes() {
    let mut out = CommandOutput::with_warnings(
        String::new(),
        serde_json::Value::Null,
        vec![
            Note::shown("already printed"),
            Note::new("see /work/\x1b]0;PROJ\x07app"),
            Note::new("diagnostic\nwith \"quotes\""),
        ],
    );
    for (text, printed) in [
        ("", ""),
        ("質問と回答", "質問と回答\n"),
        ("answer\n", "answer\n"),
        ("answer\n\n", "answer\n\n"),
    ] {
        out.markdown = text.into();
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        write_success(&out, false, &mut stdout, &mut stderr).unwrap();
        assert_eq!(stdout, printed.as_bytes());
        assert_eq!(
            stderr,
            b"note: see /work/app\nnote: diagnostic with \"quotes\"\n"
        );
    }
}

#[test]
fn json_stdout_preserves_keys_and_scalars_and_strips_all_string_values_and_notes() {
    let data = serde_json::json!({"key\u{7}": [null, false, 2, {"slug": "fix-\x1b[1mlogin\x1b[0m", "text": "回答\t\n\"引用\""}]});
    let mut info = CommandOutput::ok(String::new(), serde_json::Value::Null);
    info.notes.push(Note::shown("a\x07"));
    for (out, expected) in [
        (
            CommandOutput::ok("Sessions: 5".into(), serde_json::json!({"sessions":5})),
            r#"{"data":{"sessions":5},"degraded":false,"notes":[]}"#,
        ),
        (info, r#"{"data":null,"degraded":false,"notes":["a"]}"#),
        (
            CommandOutput::with_warnings(
                "text output only".into(),
                data,
                vec![
                    Note::new("first\nline"),
                    Note::shown("see /work/\x1b]0;PROJ\x07app"),
                ],
            ),
            r#"{"data":{"key\u0007":[null,false,2,{"slug":"fix-login","text":"回答 \n\"引用\""}]},"degraded":true,"notes":["first\nline","see /work/app"]}"#,
        ),
    ] {
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        write_success(&out, true, &mut stdout, &mut stderr).unwrap();
        assert_eq!(stdout, format!("{expected}\n").as_bytes());
        for capacity in [expected.len() / 2, expected.len()] {
            let mut partial = vec![0; capacity];
            let error =
                write_success(&out, true, &mut partial.as_mut_slice(), &mut stderr).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::WriteZero);
            assert_eq!(partial, stdout[..capacity]);
        }
        assert!(stderr.is_empty());
    }
}

#[test]
fn a_closed_stdout_allows_notes_but_other_write_errors_stop_output() {
    let out = CommandOutput::with_warnings(
        "result".into(),
        serde_json::Value::Null,
        vec![Note::shown("already printed"), Note::new("stale snapshot")],
    );
    for (failure, expected_notes) in [
        (ErrorKind::BrokenPipe, "note: stale snapshot\n"),
        (ErrorKind::Other, ""),
    ] {
        let mut stderr = Vec::new();
        let result = write_success(&out, false, &mut FailingWriter(failure), &mut stderr);
        assert_eq!(
            result.err().map(|e| e.kind()),
            (failure != ErrorKind::BrokenPipe).then_some(failure)
        );
        assert_eq!(stderr, expected_notes.as_bytes());
    }
    let mut stdout = Vec::new();
    write_success(
        &out,
        false,
        &mut stdout,
        &mut FailingWriter(ErrorKind::BrokenPipe),
    )
    .unwrap();
    assert_eq!(stdout, b"result\n");
}
