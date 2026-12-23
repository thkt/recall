use std::io::{self, ErrorKind, Write};
use std::process::ExitCode;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::ansi;
use crate::envelope::{CommandOutput, Data};
use crate::error::{ErrorEnvelope, error_envelope};
use crate::runtime::ACTIVE_PROGRESS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    Json,
    Manifest,
    Index,
    Rebuild,
}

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

pub(crate) fn finish(result: Result<CommandOutput>, format: Format) -> ExitCode {
    match result.and_then(|out| {
        write_success(&out, io::stdout().lock(), format).context("failed to write output")
    }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => fail(err),
    }
}

pub(crate) fn write_success(
    out: &CommandOutput,
    stdout: impl Write,
    format: Format,
) -> io::Result<()> {
    let mut writer = io::BufWriter::new(stdout);
    let written = match (format, &out.data) {
        (Format::Manifest, Data::Json(data)) => write_escaped_json(&mut writer, data),
        (Format::Index | Format::Rebuild, Data::Json(data)) => {
            write_index_summary(&mut writer, format, data, out)
        }
        _ => serde_json::to_writer(&mut writer, out).map_err(io::Error::from),
    };
    match written
        .and_then(|()| writer.write_all(b"\n"))
        .and_then(|()| writer.flush())
    {
        Err(e) if e.kind() == ErrorKind::BrokenPipe => Ok(()),
        result => result,
    }
}

fn write_index_summary(
    mut writer: impl Write,
    format: Format,
    data: &serde_json::Value,
    out: &CommandOutput,
) -> io::Result<()> {
    use indicatif::HumanCount;
    let quantity = |n: HumanCount, unit: &str| {
        let plural = if n.0 == 1 { "" } else { "s" };
        format!("{n} {unit}{plural}")
    };
    let stats = &data["observations"];
    let count = |key: &str| HumanCount(stats["counts"][key].as_u64().unwrap_or_default());
    let elapsed = stats["seconds"]["total"].as_f64().unwrap_or_default();
    let action = if format == Format::Rebuild {
        "Rebuilt"
    } else {
        "Indexed"
    };
    let failed = count("files_failed");
    let errors = data["failed_count"].as_u64().unwrap_or_default();
    let pending = count("chunks_remaining_snapshot");
    let warning =
        out.degraded || !out.notes.is_empty() || failed.0 > 0 || errors > 0 || pending.0 > 0;
    let mark = if warning { "!" } else { "✓" };
    writeln!(writer, "  {mark} {action} in {elapsed:.2}s\n")?;
    writeln!(
        writer,
        "    Sessions      {} stored   {} updated",
        count("sessions_stored"),
        quantity(count("files_updated_committed"), "file")
    )?;
    writeln!(
        writer,
        "    Embeddings    {} saved   {} reused",
        count("chunks_saved"),
        count("embeddings_reused_committed")
    )?;
    write!(
        writer,
        "    Failed        {}   {}",
        quantity(failed, "file"),
        quantity(HumanCount(errors), "embedding")
    )?;
    if pending.0 > 0 {
        write!(
            writer,
            "\n    Pending       {}",
            quantity(pending, "embedding")
        )?;
    }
    for note in &out.notes {
        write!(writer, "\n  ! {}", ansi::strip_control_chars(note))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
