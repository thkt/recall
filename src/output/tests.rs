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

fn output_with_text(text: &str) -> CommandOutput {
    CommandOutput::with_notes(
        text.to_owned(),
        serde_json::json!({"messages": [{"text": "回答\n\"引用\""}]}),
        true,
        vec![Note::new("diagnostic\nwith \"quotes\"")],
    )
}

#[test]
fn text_output_ends_in_exactly_the_newlines_it_had_and_adds_one_only_when_missing() {
    for (text, printed) in [
        ("", ""),
        ("質問と回答", "質問と回答\n"),
        ("answer\n", "answer\n"),
        ("answer\n\n", "answer\n\n"),
    ] {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        write_success(&output_with_text(text), false, &mut stdout, &mut stderr).unwrap();
        assert_eq!(String::from_utf8(stdout).unwrap(), printed);
        assert_eq!(stderr, b"note: diagnostic with \"quotes\"\n");
    }
}

#[test]
fn json_output_prints_one_envelope_to_stdout_and_leaves_stderr_empty() {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    write_success(
        &output_with_text("質問と回答"),
        true,
        &mut stdout,
        &mut stderr,
    )
    .unwrap();
    let printed = String::from_utf8(stdout).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&printed).unwrap(),
        serde_json::json!({
            "data": {"messages": [{"text": "回答\n\"引用\""}]},
            "degraded": true, "notes": ["diagnostic\nwith \"quotes\""],
        })
    );
    assert!(printed.ends_with("}\n"));
    assert!(stderr.is_empty());
}

#[test]
fn a_closed_stdout_allows_notes_but_other_write_errors_stop_output() {
    let out = CommandOutput::with_notes(
        "result".into(),
        serde_json::Value::Null,
        true,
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

#[test]
fn a_text_run_prints_only_the_notes_not_yet_shown_without_control_characters() {
    let out = CommandOutput::with_notes(
        String::new(),
        serde_json::json!({}),
        true,
        vec![
            Note::shown("already on stderr"),
            Note::new("see /work/\u{1b}]0;PROJ\u{7}app"),
            Note::new("first line\nsecond line"),
        ],
    );

    assert_eq!(
        render_text_notes(&out),
        "note: see /work/app\nnote: first line second line\n"
    );
}
