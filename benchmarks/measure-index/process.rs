use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::mem::{DropGuard, MaybeUninit};
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::time::Instant;

#[allow(unsafe_code)]
pub fn observe(cmd: &mut Command, output: &Path, name: &str, interrupt: bool) -> Result<Value> {
    let start = Instant::now();
    let stdout = File::create(output.join(format!("{name}.stdout")))?;
    let mut stderr = File::create(output.join(format!("{name}.stderr")))?;
    let child = cmd.stdout(stdout).stderr(Stdio::piped()).spawn()?;
    let mut child = DropGuard::new(child, |mut child| {
        let _ = child.kill();
        let _ = child.wait();
    });
    let pid = child.id().try_into()?;
    let mut interrupted = false;
    let mut counts = Value::Null;
    for line in BufReader::new(child.stderr.take().context("missing child stderr")?).lines() {
        let line = line?;
        writeln!(stderr, "{line}")?;
        if let Some(raw) = line.strip_prefix("index: embedding counts: ") {
            counts = serde_json::from_str(raw)?;
            let positive = |key: &str| -> Result<bool> {
                Ok(counts[key]
                    .as_u64()
                    .with_context(|| format!("missing {key}"))?
                    > 0)
            };
            if interrupt
                && !interrupted
                && positive("chunks_saved")?
                && positive("chunks_remaining_snapshot")?
            {
                ensure!(
                    unsafe { libc::kill(pid, libc::SIGTERM) } == 0,
                    "terminate partial run: {}",
                    io::Error::last_os_error()
                );
                interrupted = true;
            }
        }
    }
    let mut status = 0;
    let mut usage = MaybeUninit::uninit();
    loop {
        if unsafe { libc::wait4(pid, &mut status, 0, usage.as_mut_ptr()) } == pid {
            break;
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err.into());
        }
    }
    drop(DropGuard::dismiss(child));
    let status = ExitStatus::from_raw(status);
    let code = status
        .code()
        .or_else(|| status.signal().map(|s| -s))
        .context("unexpected wait status")?;
    let rss =
        unsafe { usage.assume_init() }.ru_maxrss * if cfg!(target_os = "macos") { 1 } else { 1024 };
    Ok(
        json!({"case":name,"wall_seconds":start.elapsed().as_secs_f64(),"exit_code":code,
            "interruption_requested":interrupted,"last_reported_counts":counts,"max_rss_bytes":rss}),
    )
}
