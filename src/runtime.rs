use std::{
    env,
    fs::File,
    io,
    path::{Path, PathBuf},
};
use tracing_subscriber::EnvFilter;

pub(crate) fn create_private_file(path: &Path) -> io::Result<File> {
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

pub fn home_dir() -> Option<PathBuf> {
    env::home_dir().filter(|path| !path.as_os_str().is_empty())
}

pub fn done(message: &str) {
    eprintln!("{message}");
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
