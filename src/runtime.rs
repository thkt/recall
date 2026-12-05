use std::{
    env,
    fs::{File, OpenOptions},
    io,
    path::{Path, PathBuf},
};
use tracing_subscriber::EnvFilter;

pub(crate) fn private_file_options() -> OpenOptions {
    use std::os::unix::fs::OpenOptionsExt;
    let mut options = File::options();
    options.write(true).mode(0o600);
    options
}

pub(crate) fn create_private_file(path: &Path) -> io::Result<File> {
    private_file_options().create_new(true).open(path)
}

pub fn home_dir() -> Option<PathBuf> {
    env::home_dir().filter(|path| !path.as_os_str().is_empty())
}

pub fn info(message: &str) {
    eprintln!("{message}");
}
pub fn warning(message: &str) {
    eprintln!("warning: {message}");
}
pub fn init_subscriber(filter: &str) {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| filter.into()))
        .with_writer(io::stderr)
        .try_init();
}
