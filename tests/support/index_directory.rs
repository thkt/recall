use std::{fs, path::Path};

pub const READ_ONLY_DIR_NOTE: &str = "read-only open cannot see uncheckpointed changes in the \
     write-ahead log; the directory is read-only, so copy the DB together with its `-wal` \
     (and `-shm`, if present) sidecar files elsewhere and run `recall index --db-path <copy>` \
     to checkpoint them there.";

pub fn listing(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}
