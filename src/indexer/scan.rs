use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{self, DirEntry};
use std::io;
use std::path::{Path, PathBuf};

use tracing::{debug, warn};

use super::IndexOptions;
use crate::parser::{Source, is_compressed_log, is_session_log};

pub(crate) struct SessionRoots {
    pub claude: PathBuf,
    pub codex: PathBuf,
    pub archive: Option<PathBuf>,
}

impl SessionRoots {
    pub(crate) fn resolve(home: &Path, get: impl Fn(&str) -> Option<OsString>) -> Self {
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
            claude,
            codex: codex.unwrap_or_else(|| home.join(".codex/sessions")),
            archive,
        }
    }
}

#[derive(Debug, Clone)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkippedReason {
    AllRootsMissing,
    SomeRootsMissing,
    IncompleteEnumeration,
}

impl SkippedReason {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            SkippedReason::AllRootsMissing | SkippedReason::SomeRootsMissing => "missing_root",
            SkippedReason::IncompleteEnumeration => "incomplete_enumeration",
        }
    }
}

pub(super) enum RootScan {
    ReadExcept(Vec<PathBuf>),
    Missing,
    Incomplete,
}

#[derive(PartialEq, Eq)]
pub(super) enum LogPresence {
    Seen,
    ConfirmedMissing,
    Unverified,
}

pub(super) struct ScanCoverage {
    pub(super) inputs: Vec<(PathBuf, Source)>,
    seen: HashSet<PathBuf>,
    roots: HashMap<Source, RootScan>,
}

impl ScanCoverage {
    pub(super) fn new(
        mut inputs: Vec<(PathBuf, Source)>,
        roots: HashMap<Source, RootScan>,
    ) -> Self {
        let seen: HashSet<_> = inputs.iter().map(|(path, _)| path.clone()).collect();
        // A shadowed compressed copy still protects its stored rows from cleanup.
        inputs.retain(|(path, _)| {
            !is_compressed_log(path) || !seen.contains(&path.with_extension(""))
        });
        Self {
            inputs,
            seen,
            roots,
        }
    }

    pub(super) fn skipped_roots(&self, unverified: &HashMap<Source, usize>) -> Vec<SkippedRoot> {
        [Source::Claude, Source::Codex]
            .into_iter()
            .filter_map(|source| {
                let preserved_sessions = unverified.get(&source).copied().unwrap_or(0);
                let reason = match self.roots.get(&source)? {
                    RootScan::Incomplete => SkippedReason::IncompleteEnumeration,
                    RootScan::Missing if preserved_sessions > 0 => SkippedReason::AllRootsMissing,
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

    pub(super) fn presence(&self, source: Option<Source>, path: &Path) -> LogPresence {
        if self.seen.contains(path) {
            return LogPresence::Seen;
        }
        match source.and_then(|s| self.roots.get(&s)) {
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
    let claude = scan_roots(Source::Claude, [opts.claude_dir], &mut sources);
    let codex = scan_roots(
        Source::Codex,
        [opts.codex_dir].into_iter().chain(opts.codex_archived_dir),
        &mut sources,
    );
    ScanCoverage::new(
        sources,
        HashMap::from([(Source::Claude, claude), (Source::Codex, codex)]),
    )
}

fn scan_roots<'a>(
    source: Source,
    roots: impl IntoIterator<Item = &'a Path>,
    logs: &mut Vec<(PathBuf, Source)>,
) -> RootScan {
    let mut missing = Vec::new();
    let mut any_present = false;
    let mut all_read = true;
    for root in roots {
        if !root.is_absolute() {
            warn!(
                path = %root.display(),
                "session root is not an absolute path; not reading it and keeping every {source} session",
                source = source.as_str(),
            );
            all_read = false;
            continue;
        }
        match fs::metadata(root) {
            Ok(meta) if meta.is_dir() => {
                any_present = true;
                all_read &= collect_jsonl_files(root, logs, source, 0);
            }
            Err(e)
                if !matches!(
                    e.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) =>
            {
                warn!(path = %root.display(), error = %e, "cannot inspect root");
                all_read = false;
            }
            _ => missing.push(root.to_path_buf()),
        }
    }
    if !all_read {
        RootScan::Incomplete
    } else if any_present {
        RootScan::ReadExcept(missing)
    } else {
        RootScan::Missing
    }
}

const MAX_DIR_DEPTH: usize = 10;

fn collect_jsonl_files(
    dir: &Path,
    out: &mut Vec<(PathBuf, Source)>,
    source: Source,
    depth: usize,
) -> bool {
    if depth >= MAX_DIR_DEPTH {
        warn!(
            max_depth = MAX_DIR_DEPTH,
            path = %dir.display(),
            "depth limit reached"
        );
        return false;
    }
    // Appending to a log does not update its parent directory’s mtime.
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            warn!(path = %dir.display(), error = %e, "cannot read dir");
            return false;
        }
    };
    collect_from_entries(entries, dir, out, source, depth)
}

pub(super) fn collect_from_entries(
    entries: impl Iterator<Item = io::Result<DirEntry>>,
    dir: &Path,
    out: &mut Vec<(PathBuf, Source)>,
    source: Source,
    depth: usize,
) -> bool {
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
            fully_read &= collect_jsonl_files(&path, out, source, depth + 1);
        } else if is_session_log(&path, source) {
            out.push((path, source));
        }
    }
    fully_read
}
