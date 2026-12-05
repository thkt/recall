use super::record::{
    allow_missing, host_state_dir, next_nonce, publish_private_file, record_key,
    warn_unless_missing, write_atomically,
};
use std::{
    env,
    ffi::{CStr, OsString},
    fs::{self, File, TryLockError},
    io,
    path::{Path, PathBuf},
    process, ptr,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const HANG_AFTER_THE_PROBE_CHILD_TIMEOUT: Duration = Duration::from_secs(30);

pub(super) fn host_key(model: &str) -> io::Result<String> {
    let binary = fs::metadata(env::current_exe()?)?;
    let modified = binary
        .modified()?
        .duration_since(UNIX_EPOCH)
        .map_err(io::Error::other)?;
    Ok(environment_key(
        binary.len(),
        modified.as_nanos(),
        model,
        &sysctl_string(c"kern.osversion")?,
        &sysctl_string(c"hw.model")?,
        env::vars_os(),
    ))
}

fn environment_key(
    binary_len: u64,
    modified_ns: u128,
    model: &str,
    os_build: &str,
    hardware: &str,
    vars: impl IntoIterator<Item = (OsString, OsString)>,
) -> String {
    let mut ggml: Vec<_> = vars
        .into_iter()
        .filter(|(name, _)| name.as_encoded_bytes().starts_with(b"GGML_"))
        .collect();
    ggml.sort();
    let fields: [&[u8]; 7] = [
        b"recall-probe-record-v1",
        &binary_len.to_le_bytes(),
        &modified_ns.to_le_bytes(),
        model.as_bytes(),
        os_build.as_bytes(),
        hardware.as_bytes(),
        &ggml.len().to_le_bytes(),
    ];
    let vars = ggml
        .iter()
        .flat_map(|(name, value)| [name.as_encoded_bytes(), value.as_encoded_bytes()]);
    record_key(fields.into_iter().chain(vars))
}

#[allow(unsafe_code)]
fn sysctl_string(name: &CStr) -> io::Result<String> {
    let read = |buffer: Option<&mut [u8]>| {
        let (out, mut len) = buffer.map_or((ptr::null_mut(), 0), |buf| {
            (buf.as_mut_ptr().cast(), buf.len())
        });
        let status =
            unsafe { libc::sysctlbyname(name.as_ptr(), out, &raw mut len, ptr::null_mut(), 0) };
        if status == 0 {
            Ok(len)
        } else {
            Err(io::Error::last_os_error())
        }
    };
    let mut buf = vec![0_u8; read(None)?];
    let len = read(Some(&mut buf))?;
    buf.truncate(len);
    Ok(String::from_utf8_lossy(&buf)
        .trim_end_matches('\0')
        .to_owned())
}

pub(crate) struct ProbeRecords {
    dir: PathBuf,
    key: String,
}

impl ProbeRecords {
    pub(crate) fn new(dir: impl Into<PathBuf>, key: impl Into<String>) -> Self {
        Self {
            dir: dir.into(),
            key: key.into(),
        }
    }

    pub(super) fn host(model_identity: &str) -> Option<Self> {
        let dir = host_state_dir("probe")?;
        let key = host_key(model_identity)
            .inspect_err(|error| tracing::warn!(%error, "probe record environment unavailable; the isolated probe runs"))
            .ok()?;
        Some(Self::new(dir, key))
    }

    fn path(&self, suffix: &str) -> PathBuf {
        self.dir.join(format!("{}.{suffix}", self.key))
    }

    pub(super) fn try_skipping(&self) -> Option<RunningMarker> {
        if !self.may_skip() {
            return None;
        }
        self.begin_skipped_load().inspect_err(|error| {
            tracing::warn!(%error, "could not mark the skipped model load; running the isolated probe");
        }).ok()
    }

    pub(super) fn may_skip(&self) -> bool {
        if self.no_skip() || !self.recorded() {
            return false;
        }
        match self.found_abandoned_marker() {
            Ok(false) => true,
            Err(error) => {
                tracing::warn!(%error, "could not inspect the skipped model load markers; the isolated probe runs");
                false
            }
            Ok(true) => {
                tracing::warn!(
                    "a model load that skipped the isolated probe did not finish; this environment runs the probe from now on"
                );
                self.forbid_skipping();
                false
            }
        }
    }

    pub(super) fn no_skip(&self) -> bool {
        !allow_missing(fs::symlink_metadata(self.path("no-skip")))
            .inspect_err(|error| tracing::warn!(%error, "could not check the model probe no-skip marker; the isolated probe runs"))
            .is_ok_and(|marker| marker.is_none())
    }

    fn recorded(&self) -> bool {
        warn_unless_missing(fs::read_to_string(self.path("ok")), |error| {
            tracing::warn!(%error, "could not read the model probe record; the isolated probe runs");
        })
        .is_some_and(|content| content.trim() == self.key)
    }

    fn found_abandoned_marker(&self) -> io::Result<bool> {
        let prefix = format!("{}.", self.key);
        for entry in fs::read_dir(&self.dir)? {
            let path = entry?.path();
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            if !(name.starts_with(&prefix) && name.ends_with(".running")) {
                continue;
            }
            let Some(file) = allow_missing(File::open(&path))? else {
                continue;
            };
            if marker_is_abandoned(&path, &file)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn forbid_skipping(&self) {
        if let Err(error) = write_atomically(&self.path("no-skip"), "") {
            tracing::warn!(%error, "could not record that this environment must run the probe");
        }
        self.clear();
    }

    pub(super) fn record_success(&self) {
        if let Err(error) = write_atomically(&self.path("ok"), &self.key) {
            tracing::warn!(%error, "could not record the successful model probe");
        }
    }

    pub(super) fn clear(&self) {
        warn_unless_missing(fs::remove_file(self.path("ok")), |error| {
            tracing::warn!(%error, "could not clear the model probe record");
        });
    }

    pub(super) fn begin_skipped_load(&self) -> io::Result<RunningMarker> {
        fs::create_dir_all(&self.dir)?;
        let id = format!("{}.{}", process::id(), next_nonce());
        let staging = self.dir.join(format!(".{}.{id}.starting", self.key));
        let path = self.path(&format!("{id}.running"));
        let lock = publish_private_file(&staging, &path, |file| file.lock())?;
        Ok(RunningMarker { path, _lock: lock })
    }
}

pub(super) struct RunningMarker {
    path: PathBuf,
    _lock: File,
}

impl RunningMarker {
    pub(super) fn finish(self) {
        // why-not: never release the lock before this unlink, or a reader takes the unlocked marker for a crash
        if let Err(error) = fs::remove_file(&self.path) {
            tracing::warn!(%error, "could not remove the skipped model load marker");
        }
    }
}

fn marker_is_abandoned(path: &Path, file: &File) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    match file.try_lock() {
        Ok(()) => {
            let opened = file.metadata()?;
            Ok(allow_missing(fs::metadata(path))?.is_some_and(|current| {
                (current.dev(), current.ino()) == (opened.dev(), opened.ino())
            }))
        }
        Err(TryLockError::WouldBlock) => {
            let age = SystemTime::now()
                .duration_since(file.metadata()?.modified()?)
                .unwrap_or_default();
            Ok(age > HANG_AFTER_THE_PROBE_CHILD_TIMEOUT)
        }
        Err(TryLockError::Error(error)) => Err(error),
    }
}

#[cfg(test)]
#[path = "probe_record_tests.rs"]
mod tests;
