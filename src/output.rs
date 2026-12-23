use std::io::{self, ErrorKind, Write};
use std::process::ExitCode;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::envelope::{CommandOutput, Data};
use crate::error::{ErrorEnvelope, error_envelope};
use crate::runtime::ACTIVE_PROGRESS;

fn write_escaped_json(mut writer: impl Write, value: &impl Serialize) -> io::Result<()> {
    let json = serde_json::to_string(value)?;
    let mut start = 0;
    for (offset, c) in json.char_indices().filter(|(_, c)| c.is_control()) {
        writer.write_all(&json.as_bytes()[start..offset])?;
        write!(writer, "\\u{:04x}", u32::from(c))?;
        start = offset + c.len_utf8();
    }
    writer.write_all(&json.as_bytes()[start..])
}

fn write_failure(
    mut stderr: impl Write,
    report: &ErrorEnvelope,
    had_progress: bool,
) -> io::Result<()> {
    if had_progress {
        writeln!(stderr)?;
    }
    write_escaped_json(&mut stderr, report)?;
    writeln!(stderr)
}

pub(crate) fn fail(error: anyhow::Error) -> ExitCode {
    let report = error
        .downcast::<ErrorEnvelope>()
        .unwrap_or_else(|err| error_envelope(&err));
    let had_progress = ACTIVE_PROGRESS.lock().unwrap().take().is_some();
    let _ = write_failure(io::stderr().lock(), &report, had_progress);
    report.exit_code()
}

pub(crate) fn finish(result: Result<CommandOutput>, manifest: bool) -> ExitCode {
    match result.and_then(|out| {
        write_success(&out, io::stdout().lock(), manifest).context("failed to write output")
    }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => fail(err),
    }
}

pub(crate) fn write_success(
    out: &CommandOutput,
    stdout: impl Write,
    manifest: bool,
) -> io::Result<()> {
    let mut writer = io::BufWriter::new(stdout);
    let written = if manifest && let Data::Json(data) = &out.data {
        write_escaped_json(&mut writer, data)
    } else {
        serde_json::to_writer(&mut writer, out).map_err(io::Error::from)
    };
    match written
        .and_then(|()| writer.write_all(b"\n"))
        .and_then(|()| writer.flush())
    {
        Err(e) if e.kind() == ErrorKind::BrokenPipe => Ok(()),
        result => result,
    }
}

#[cfg(test)]
mod tests;
