use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{self, DirEntry};
use std::io;
use std::iter;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tracing::{debug, warn};

use super::IndexOptions;
use crate::parser::{Source, is_compressed_log, is_session_log};

impl IndexOptions {
    pub(crate) fn resolve(
        home: &Path,
        force: bool,
        get: impl Fn(&str) -> Option<OsString>,
    ) -> Self {
        let claude = get("RECALL_CLAUDE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                get("CLAUDE_CONFIG_DIR")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| home.join(".claude"))
                    .join("projects")
            });
        let codex = get("RECALL_CODEX_DIR").map(PathBuf::from);
        let archive = match get("RECALL_CODEX_ARCHIVED_DIR") {
            Some(dir) => (!dir.is_empty()).then(|| PathBuf::from(dir)),
            None => codex
                .is_none()
                .then(|| home.join(".codex/archived_sessions")),
        };
        Self {
            force,
            claude_dir: claude,
            codex_dir: codex.unwrap_or_else(|| home.join(".codex/sessions")),
            codex_archived_dir: archive,
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SkippedRoot {
    pub source: Source,
    pub preserved_sessions: usize,
    pub reason: SkippedReason,
}

impl SkippedRoot {
    pub(crate) fn note(&self) -> String {
        let source = self.source.as_str();
        let preserved = self.preserved_sessions;
        match self.reason {
            SkippedReason::SomeRootsMissing => format!(
                "a {source} root is unavailable — preserved {preserved} existing session(s) under it and reconciled the rest; re-run `recall index` once the root is back so a full scan can reconcile them"
            ),
            SkippedReason::AllRootsMissing => format!(
                "{source} root unavailable — preserved {preserved} existing session(s), none deleted this run; re-run `recall index` once the root is back so a full scan can reconcile any genuinely deleted sessions"
            ),
            SkippedReason::IncompleteEnumeration if preserved == 0 => format!(
                "{source} root could not be fully read; some sessions may be missing from the index. check that the root is an absolute path and check the directory's permissions and access, then re-run `recall index`"
            ),
            SkippedReason::IncompleteEnumeration => format!(
                "{source} root could not be fully read — preserved {preserved} existing session(s), none deleted this run; check that the root is an absolute path and check the directory's permissions and access, then re-run `recall index` so the next full scan can reconcile any genuinely deleted sessions"
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SkippedReason {
    #[serde(rename = "missing_root")]
    AllRootsMissing,
    #[serde(rename = "missing_root")]
    SomeRootsMissing,
    IncompleteEnumeration,
}

pub(super) enum RootScan {
    ReadExcept(Vec<PathBuf>),
    Missing(Vec<PathBuf>),
    Incomplete,
}

#[derive(PartialEq, Eq)]
pub(super) enum LogPresence {
    Seen,
    ConfirmedMissing,
    Unverified,
}

pub(super) type LogInput = (Arc<Path>, Source);

pub(super) struct ScanCoverage {
    pub(super) inputs: Vec<LogInput>,
    pub(super) seen: HashSet<Arc<Path>>,
    roots: BTreeMap<Source, RootScan>,
}

pub(super) fn shadowed(path: &Path, seen: &HashSet<Arc<Path>>) -> bool {
    is_compressed_log(path) && seen.contains(path.with_extension("").as_path())
}

impl ScanCoverage {
    pub(super) fn new(mut inputs: Vec<LogInput>, roots: BTreeMap<Source, RootScan>) -> Self {
        let seen: HashSet<_> = inputs.iter().map(|(path, _)| path.clone()).collect();
        inputs.retain(|(path, _)| !shadowed(path, &seen));
        Self {
            inputs,
            seen,
            roots,
        }
    }

    pub(super) fn skipped_roots(&self, unverified: &HashMap<Source, usize>) -> Vec<SkippedRoot> {
        self.roots
            .iter()
            .filter_map(|(&source, scan)| {
                let preserved_sessions = unverified.get(&source).copied().unwrap_or(0);
                let reason = match scan {
                    RootScan::Incomplete => SkippedReason::IncompleteEnumeration,
                    RootScan::Missing(_) if preserved_sessions > 0 => {
                        SkippedReason::AllRootsMissing
                    }
                    RootScan::ReadExcept(paths) if preserved_sessions > 0 && !paths.is_empty() => {
                        SkippedReason::SomeRootsMissing
                    }
                    _ => return None,
                };
                Some(SkippedRoot {
                    source,
                    preserved_sessions,
                    reason,
                })
            })
            .collect()
    }

    pub(super) fn presence(&self, source: Source, path: &Path) -> LogPresence {
        if self.seen.contains(path) {
            return LogPresence::Seen;
        }
        match self.roots.get(&source) {
            Some(RootScan::ReadExcept(missing))
                if !missing.iter().any(|root| path.starts_with(root)) =>
            {
                LogPresence::ConfirmedMissing
            }
            _ => LogPresence::Unverified,
        }
    }
}

pub(super) fn collect_sources(opts: &IndexOptions) -> ScanCoverage {
    let mut sources = Vec::new();
    let roots = [
        (Source::Claude, &opts.claude_dir, None),
        (
            Source::Codex,
            &opts.codex_dir,
            opts.codex_archived_dir.as_deref(),
        ),
    ]
    .map(|(source, live, archive)| {
        let roots = iter::once(live.as_path()).chain(archive);
        (source, scan_roots(source, roots, &mut sources))
    });
    ScanCoverage::new(sources, roots.into())
}

fn scan_roots<'a>(
    source: Source,
    roots: impl IntoIterator<Item = &'a Path>,
    logs: &mut Vec<LogInput>,
) -> RootScan {
    use RootScan::{Incomplete, Missing, ReadExcept};
    let mut state = Missing(Vec::new());
    for root in roots {
        if !root.is_absolute() {
            warn!(
                path = %root.display(),
                "session root is not an absolute path; not reading it and keeping every {source} session",
                source = source.as_str(),
            );
            state = Incomplete;
            continue;
        }
        match fs::metadata(root) {
            Ok(meta) if meta.is_dir() => {
                let complete = collect_jsonl_files(root, logs, source, 0, &|dir| fs::read_dir(dir));
                state = match (complete, state) {
                    (true, Missing(paths) | ReadExcept(paths)) => ReadExcept(paths),
                    _ => Incomplete,
                };
            }
            Err(e)
                if !matches!(
                    e.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) =>
            {
                warn!(path = %root.display(), error = %e, "cannot inspect root");
                state = Incomplete;
            }
            _ => {
                if let Missing(paths) | ReadExcept(paths) = &mut state {
                    paths.push(root.to_path_buf());
                }
            }
        }
    }
    state
}

const MAX_DIR_DEPTH: usize = 10;

pub(super) fn collect_jsonl_files<I: Iterator<Item = io::Result<DirEntry>>>(
    dir: &Path,
    out: &mut Vec<LogInput>,
    source: Source,
    depth: usize,
    read_dir: &impl Fn(&Path) -> io::Result<I>,
) -> bool {
    if depth >= MAX_DIR_DEPTH {
        warn!(
            max_depth = MAX_DIR_DEPTH,
            path = %dir.display(),
            "depth limit reached"
        );
        return false;
    }
    let entries = match read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            warn!(path = %dir.display(), error = %e, "cannot read dir");
            return false;
        }
    };
    let mut fully_read = true;
    for entry in entries {
        let (entry, ft) = match entry.and_then(|e| e.file_type().map(|ft| (e, ft))) {
            Ok(pair) => pair,
            Err(e) => {
                warn!(path = %dir.display(), error = %e, "cannot read entry");
                fully_read = false;
                continue;
            }
        };
        if ft.is_symlink() {
            debug!(path = %entry.path().display(), "skipping symlink");
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            fully_read &= collect_jsonl_files(&path, out, source, depth + 1, read_dir);
        } else if is_session_log(&path, source) {
            out.push((path.into(), source));
        }
    }
    fully_read
}
