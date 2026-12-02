use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr;

use anyhow::{Context, Result};

// mmap owns the address range until the operation completes. No mapped bytes are
// dereferenced: msync and mincore take only the original address and length.
#[allow(unsafe_code)]
fn mapped<T>(path: &Path, op: impl FnOnce(*mut c_void, usize) -> Result<T>) -> Result<T> {
    let file = File::open(path)?;
    let size = usize::try_from(file.metadata()?.len())?;
    let address = unsafe {
        libc::mmap(
            ptr::null_mut(),
            size,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            0,
        )
    };
    if address == libc::MAP_FAILED {
        return Err(io::Error::last_os_error()).with_context(|| {
            format!(
                "cannot map {}",
                path.file_name().unwrap_or_default().to_string_lossy()
            )
        });
    }
    let result = op(address, size);
    unsafe { libc::munmap(address, size) };
    result
}

fn checked(code: i32, op: &str, path: &Path) -> Result<()> {
    if code != 0 {
        return Err(io::Error::last_os_error()).with_context(|| {
            format!(
                "{op} failed for {}",
                path.file_name().unwrap_or_default().to_string_lossy()
            )
        });
    }
    Ok(())
}

#[allow(unsafe_code)]
pub(super) fn fraction_in_memory(path: &Path) -> Result<f64> {
    mapped(path, |address, size| {
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
        let mut pages = vec![0_u8; size.div_ceil(page)];
        checked(
            unsafe { libc::mincore(address, size, pages.as_mut_ptr().cast()) },
            "mincore",
            path,
        )?;
        Ok(pages.iter().filter(|&&page| page & 1 != 0).count() as f64 / pages.len() as f64)
    })
}

#[allow(unsafe_code)]
pub(super) fn drop_files(files: &[PathBuf]) -> Result<f64> {
    for path in files {
        mapped(path, |addr, len| {
            checked(
                unsafe { libc::msync(addr, len, libc::MS_INVALIDATE) },
                "msync",
                path,
            )
        })?;
    }
    files.iter().try_fold(0.0, |peak, path| {
        Ok(f64::max(peak, fraction_in_memory(path)?))
    })
}

#[cfg(test)]
#[test]
fn failed_cache_operations_identify_the_file() {
    for name in ["mincore", "msync"] {
        assert_eq!(
            checked(-1, name, Path::new("index.db"))
                .unwrap_err()
                .to_string(),
            format!("{name} failed for index.db")
        );
    }
}
