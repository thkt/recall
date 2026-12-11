use super::record::record_key;
use std::{
    env,
    ffi::{CStr, OsString},
    fs, io, ptr,
    time::UNIX_EPOCH,
};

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

#[cfg(test)]
#[path = "probe_record_tests.rs"]
mod tests;
