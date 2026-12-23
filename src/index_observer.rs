use crate::runtime;
use indicatif::{HumanCount, ProgressBar, ProgressFinish, ProgressStyle};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::{self, Write};
#[cfg(test)]
use std::rc::Rc;
use std::time::{Duration, Instant};

type Reporter = Box<dyn Fn(&Observer, &str)>;

#[derive(Default)]
pub(crate) struct Observer {
    seconds: RefCell<BTreeMap<&'static str, f64>>,
    counts: RefCell<BTreeMap<&'static str, usize>>,
    reporter: Option<Reporter>,
    command: Option<&'static str>,
}

impl Observer {
    pub(crate) fn human(force: bool) -> Self {
        Self {
            command: Some(if force { "rebuild" } else { "index" }),
            reporter: None,
            seconds: RefCell::default(),
            counts: RefCell::default(),
        }
    }

    fn progress_header(&self, command: &str) -> String {
        use std::fmt::Write;
        let mut header = format!("  recall {command}\n\n");
        let seconds = self.seconds.borrow();
        let counts = self.counts.borrow();
        for (stage, label, key, unit) in [
            ("enumeration", "Scanning logs", "files_discovered", "files"),
            (
                "fts_transaction",
                "Indexing",
                "files_updated_committed",
                "updated",
            ),
            (
                "chunking",
                "Chunking",
                "sessions_chunked_committed",
                "sessions",
            ),
        ] {
            if let (Some(time), Some(&n)) = (seconds.get(stage), counts.get(key)) {
                let unit = if n == 1 {
                    unit.trim_end_matches('s')
                } else {
                    unit
                };
                let amount = HumanCount(n as u64).to_string();
                writeln!(header, "  ✓ {label:<14} {amount:>7} {unit:<8} {time:>6.2}s").unwrap();
            }
        }
        if let Some(&saved) = counts.get("chunks_saved")
            && saved > 0
        {
            let mark = if Some(&saved) == counts.get("chunks_pending_snapshot") {
                "✓"
            } else {
                "!"
            };
            let amount = HumanCount(saved as u64).to_string();
            writeln!(header, "  {mark} Embedding      {amount:>7} saved").unwrap();
        }
        header
    }

    pub(crate) fn detailed(&self) -> bool {
        self.reporter.is_some()
    }

    pub(crate) fn progress_bar(
        &self,
        label: &'static str,
        total: Option<usize>,
    ) -> Option<ProgressBar> {
        let command = self.command?;
        if total == Some(0) {
            return None;
        }
        let template = if total.is_some() {
            "{prefix}  {spinner:.cyan} {msg}  {wide_bar:.cyan/dim} {human_pos}/{human_len} {percent}%"
        } else {
            "{prefix}  {spinner:.cyan} {msg}  {elapsed_precise}"
        };
        let style = ProgressStyle::with_template(template)
            .expect("valid progress template")
            .progress_chars("━╸─");
        let bar = ProgressBar::new_spinner()
            .with_style(style)
            .with_prefix(self.progress_header(command))
            .with_message(label)
            .with_finish(ProgressFinish::AndClear);
        if let Some(total) = total {
            bar.set_length(total as u64);
        }
        *runtime::ACTIVE_PROGRESS.lock().unwrap() = Some(bar.downgrade());
        bar.enable_steady_tick(Duration::from_millis(100));
        Some(bar)
    }

    pub(crate) fn stderr() -> Self {
        Self::with_reporter(|_, line| {
            let _ = writeln!(io::stderr().lock(), "{line}");
        })
    }

    pub(crate) fn with_reporter(reporter: impl Fn(&Observer, &str) + 'static) -> Self {
        Self {
            reporter: Some(Box::new(reporter)),
            command: None,
            seconds: RefCell::default(),
            counts: RefCell::default(),
        }
    }

    fn emit(&self, line: impl FnOnce() -> String) {
        if let Some(report) = &self.reporter {
            report(self, &line());
        }
    }

    pub(crate) fn set_counts(&self, counts: impl IntoIterator<Item = (&'static str, usize)>) {
        self.counts.borrow_mut().extend(counts);
    }

    pub(crate) fn recorded_count(&self, key: &'static str) -> usize {
        self.counts.borrow()[key]
    }

    pub(crate) fn update_count(&self, key: &'static str, update: impl FnOnce(usize) -> usize) {
        let mut counts = self.counts.borrow_mut();
        let value = counts.entry(key).or_default();
        *value = update(*value);
    }

    pub(crate) fn add_count(&self, key: &'static str, amount: usize) {
        self.update_count(key, |count| count + amount);
    }

    pub(crate) fn add_seconds(&self, key: &'static str, seconds: f64) {
        *self.seconds.borrow_mut().entry(key).or_default() += seconds;
    }

    pub(crate) fn seconds(&self, key: &'static str) -> f64 {
        self.seconds.borrow().get(key).copied().unwrap_or_default()
    }

    pub(crate) fn stage(&self, name: &'static str) -> Stage<'_> {
        self.emit(|| format!("index: {name}: started (not yet complete)"));
        let bar = match name {
            "model_load_probe_wait" => self.progress_bar("Loading model", None),
            "enumeration" => self.progress_bar("Scanning logs", None),
            "parse_fts" if self.command.is_some() => {
                self.progress_bar("Indexing", Some(self.recorded_count("files_discovered")))
            }
            "fts_finalize" => self.progress_bar("Finalizing index", None),
            "compaction" => self.progress_bar("Compacting database", None),
            _ => None,
        };
        Stage {
            bar,
            observer: self,
            name,
            start: Instant::now(),
            measured: None,
            last: Instant::now(),
            state: "unfinished; only earlier commit notifications confirm saves",
        }
    }

    pub(crate) fn start_embedding(&self, pending: usize) {
        self.set_counts([
            ("chunks_pending_snapshot", pending),
            ("chunks_unattempted", pending),
            ("inference_batches", 0),
            ("inference_chunks", 0),
            ("chunks_saved", 0),
            ("chunks_failed", 0),
            ("chunks_stale", 0),
            ("chunks_save_failed", 0),
        ]);
        self.embedding_progress();
    }

    fn observed_counts(&self) -> serde_json::Value {
        let counts = self.counts.borrow();
        let mut observed = serde_json::json!(*counts);
        if let Some(total) = counts.get("chunks_pending_snapshot") {
            observed["chunks_remaining_snapshot"] = (total - counts["chunks_saved"]).into();
        }
        observed
    }

    pub(crate) fn embedding_progress(&self) {
        self.emit(|| format!("index: embedding counts: {}", self.observed_counts()));
    }

    pub(crate) fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({ "seconds": *self.seconds.borrow(), "counts": self.observed_counts() })
    }
}

pub(crate) struct Stage<'a> {
    bar: Option<ProgressBar>,
    observer: &'a Observer,
    name: &'static str,
    start: Instant,
    measured: Option<Duration>,
    last: Instant,
    state: &'static str,
}

impl Stage<'_> {
    pub(crate) fn progress(&mut self, processed: usize, total: usize) {
        if self.name == "chunking" && processed == 0 {
            self.bar = self.observer.progress_bar("Chunking", Some(total));
            return;
        }
        if let Some(bar) = &self.bar {
            bar.set_position(processed as u64);
        }
        if processed != total && self.last.elapsed() < Duration::from_secs(1) {
            return;
        }
        self.last = Instant::now();
        self.observer.emit(|| {
            format!(
                "index: {}: processed={processed}/{total} unprocessed={} committed=0",
                self.name,
                total.saturating_sub(processed)
            )
        });
    }

    pub(crate) fn finish_measured(mut self, state: &'static str, duration: Duration) {
        self.measured = Some(duration);
        self.finish(state);
    }

    pub(crate) fn finish(mut self, state: &'static str) {
        self.state = state;
    }
}

impl Drop for Stage<'_> {
    fn drop(&mut self) {
        let seconds = self
            .measured
            .unwrap_or_else(|| self.start.elapsed())
            .as_secs_f64();
        self.observer.add_seconds(self.name, seconds);
        self.observer
            .emit(|| format!("index: {}: {} ({seconds:.6}s)", self.name, self.state));
    }
}

impl Drop for Observer {
    fn drop(&mut self) {
        self.emit(|| format!("index: observations: {}", self.snapshot()));
    }
}

#[cfg(test)]
pub(crate) fn recording() -> (Observer, Rc<RefCell<Vec<String>>>) {
    recording_with(|_, _| {})
}

#[cfg(test)]
pub(crate) fn recording_with(
    after_line: impl Fn(&Observer, &str) + 'static,
) -> (Observer, Rc<RefCell<Vec<String>>>) {
    let lines = Rc::new(RefCell::new(Vec::new()));
    let output = Rc::clone(&lines);
    let observer = Observer::with_reporter(move |observer, line| {
        output.borrow_mut().push(line.to_owned());
        after_line(observer, line);
    });
    (observer, lines)
}

#[cfg(test)]
pub(crate) fn stable_lines(lines: &[String]) -> Vec<&str> {
    lines
        .iter()
        .filter_map(|line| {
            if let Some((_, progress)) = line.split_once("processed=")
                && let Some((fraction, _)) = progress.split_once(' ')
                && let Some((done, total)) = fraction.split_once('/')
                && done != total
            {
                return None;
            }
            if let Some((text, suffix)) = line.rsplit_once(" (")
                && let Some(seconds) = suffix.strip_suffix("s)")
                && seconds.parse::<f64>().is_ok()
            {
                return Some(text);
            }
            Some(line.as_str())
        })
        .collect()
}

#[cfg(test)]
mod tests;
