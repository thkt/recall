use anyhow::Result;
use itertools::Itertools;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

pub(super) fn digest_hex(bytes: &[u8]) -> String {
    format!("{:02x}", bytes.iter().format(""))
}

pub(super) fn sha256_hex(bytes: impl AsRef<[u8]>) -> String {
    digest_hex(&Sha256::digest(bytes))
}

pub(crate) fn hash_file(path: &Path) -> Result<String> {
    let mut h = Sha256::new();
    let mut f = File::open(path)?;
    let mut buf = vec![0; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(digest_hex(&h.finalize()))
}
