use std::io::{self, ErrorKind, Write};
use std::process::ExitCode;

use anyhow::{Context, Result};

use crate::ansi;
use crate::envelope::CommandOutput;
use crate::error::error_envelope;

pub(crate) fn finish(result: Result<CommandOutput>, json_mode: bool) -> ExitCode {
    let result = result.and_then(|out| {
        write_success(
            &out,
            json_mode,
            &mut io::stdout().lock(),
            &mut io::stderr().lock(),
        )
        .context("failed to write output")
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let report = error_envelope(&err);
            if json_mode {
                eprintln!("{}", report.json());
            } else {
                eprintln!("error: {err:#}");
            }
            report.exit_code()
        }
    }
}

pub(crate) fn write_success(
    out: &CommandOutput,
    json_mode: bool,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> io::Result<()> {
    let written = if json_mode {
        serde_json::to_writer(&mut *stdout, out)
            .map_err(io::Error::from)
            .and_then(|()| stdout.write_all(b"\n"))
    } else {
        match out.markdown.as_str() {
            "" => Ok(()),
            text if text.ends_with('\n') => stdout.write_all(text.as_bytes()),
            text => writeln!(stdout, "{text}"),
        }
    };
    if let Err(e) = written
        && e.kind() != ErrorKind::BrokenPipe
    {
        return Err(e);
    }
    if !json_mode {
        let _ = stderr.write_all(render_text_notes(out).as_bytes());
    }
    Ok(())
}

pub(crate) fn render_text_notes(out: &CommandOutput) -> String {
    let mut result = String::new();
    for note in out.notes.iter().filter(|note| !note.shown) {
        let mut clean = ansi::strip_control_chars(&note.text);
        if clean.contains('\n') {
            clean = clean.replace('\n', " ").into();
        }
        result.extend(["note: ", &clean, "\n"]);
    }
    result
}

#[cfg(test)]
mod tests;
