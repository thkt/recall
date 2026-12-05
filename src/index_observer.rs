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
}

impl Observer {
    pub(crate) fn stderr() -> Self {
        Self::with_reporter(|_, line| {
            let _ = writeln!(io::stderr().lock(), "{line}");
        })
    }

    pub(crate) fn with_reporter(reporter: impl Fn(&Observer, &str) + 'static) -> Self {
        Self {
            reporter: Some(Box::new(reporter)),
            seconds: RefCell::default(),
            counts: RefCell::default(),
        }
    }

    fn emit(&self, line: impl FnOnce() -> String) {
        if let Some(report) = &self.reporter {
            report(self, &line());
        }
    }

    pub(crate) fn warn(&self, message: &str) {
        self.emit(|| format!("warning: {message}"));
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
        Stage {
            observer: self,
            name,
            start: Instant::now(),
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
    observer: &'a Observer,
    name: &'static str,
    start: Instant,
    last: Instant,
    state: &'static str,
}

impl Stage<'_> {
    pub(crate) fn progress(&mut self, processed: usize, total: usize) {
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

    pub(crate) fn finish(mut self, state: &'static str) {
        self.state = state;
    }
}

impl Drop for Stage<'_> {
    fn drop(&mut self) {
        let seconds = self.start.elapsed().as_secs_f64();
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
