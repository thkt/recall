use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::mem::MaybeUninit;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::time::Instant;

// wait4 returns peak RSS for this child only, even after earlier, larger runs.
#[allow(unsafe_code)]
pub fn observe(cmd: &mut Command, output: &Path, name: &str, interrupt: bool) -> Result<Value> {
    let start = Instant::now();
    let stdout = File::create(output.join(format!("{name}.stdout")))?;
    let mut stderr = File::create(output.join(format!("{name}.stderr")))?;
    let mut child = cmd.stdout(stdout).stderr(Stdio::piped()).spawn()?;
    let pid = child.id().try_into()?;
    let mut interrupted = false;
    let mut counts = Value::Null;
    let result = (|| -> Result<_> {
        for line in BufReader::new(child.stderr.take().context("missing child stderr")?).lines() {
            let line = line?;
            writeln!(stderr, "{line}")?;
            if let Some(raw) = line.strip_prefix("index: embedding counts: ") {
                counts = serde_json::from_str(raw)?;
                if interrupt
                    && !interrupted
                    && counts["chunks_saved"]
                        .as_u64()
                        .context("missing chunks_saved")?
                        > 0
                    && counts["chunks_remaining_snapshot"]
                        .as_u64()
                        .context("missing chunks_remaining_snapshot")?
                        > 0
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
        let status = ExitStatus::from_raw(status);
        let code = status
            .code()
            .or_else(|| status.signal().map(|s| -s))
            .context("unexpected wait status")?;
        let rss = unsafe { usage.assume_init() }.ru_maxrss
            * if cfg!(target_os = "macos") { 1 } else { 1024 };
        Ok(
            json!({"case":name,"wall_seconds":start.elapsed().as_secs_f64(),"exit_code":code,
            "interruption_requested":interrupted,"last_reported_counts":counts,"max_rss_bytes":rss}),
        )
    })();
    if result.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    result
}
