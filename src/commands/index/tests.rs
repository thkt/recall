use super::*;
use crate::db::embeddings;
use crate::search;
use crate::test_support::TestSql as _;
use crate::test_support::claude::question as question_record;
use crate::test_support::{
    SessionLogs, mock_loader, printed_json_without_stage_timings, single_file_embedding_report,
};
use rusqlite::{Connection, types::Value::Blob};
use std::{fs, sync::Arc, time::Duration};

mod compaction;

impl SessionLogs {
    pub(crate) fn db_path(&self) -> PathBuf {
        self.tmp.path().join("recall.db")
    }

    fn run(&self, force: bool, model: impl FnOnce() -> EmbedderLoad) -> CommandOutput {
        self.run_observed(force, model, index_observer::Observer::stderr())
            .unwrap()
    }

    pub(crate) fn run_observed(
        &self,
        force: bool,
        model: impl FnOnce() -> EmbedderLoad,
        observer: index_observer::Observer,
    ) -> Result<CommandOutput> {
        index_and_report_observed(&Some(self.db_path()), &self.opts(force), model, observer)
    }

    fn db(&self) -> Connection {
        open_or_create_db(&self.db_path()).unwrap()
    }

    fn embed_first(&self) {
        self.run(false, mock_loader);
        self.db().assert_count("vec_chunks", 1);
    }

    fn write(&self, name: &str, question: &str) -> PathBuf {
        let file = self.claude.join(name);
        fs::write(&file, question_record(question)).unwrap();
        file
    }

    fn hits(&self, query: &str) -> usize {
        search::search(&self.db(), query, &search::SearchOptions::default())
            .unwrap()
            .len()
    }
}

fn missing_model() -> EmbedderLoad {
    Err(DegradedReason::NotInstalled)
}
#[test]
fn index_reports_failed_inference_keeps_searchable_text_and_retries_only_the_pending_chunk() {
    for (saved, batches, metadata_bytes) in [(0, 1, 96), (128, 2, 6144)] {
        let index = SessionLogs::new("claude", "s1.jsonl");
        let turn = |text| question_record(text) + "\n";
        let pending = "quokka rebuild probe";
        let preceding = "wombat batch";
        let mut log = turn(preceding).repeat(saved);
        log.push_str(&turn(pending));
        fs::write(index.claude.join("s1.jsonl"), log).unwrap();
        let embedder = Arc::new(embedder::MockEmbedder::failing_on([pending]));
        let failed = index_and_report_observed(
            &Some(index.db_path()),
            &index.opts(false),
            || Ok(embedder.clone()),
            index_observer::Observer::default(),
        )
        .unwrap();
        let saved = saved as u64;
        let bytes = preceding.len() as u64 * saved + pending.len() as u64;
        assert_eq!(
            printed_json_without_stage_timings(&failed),
            single_file_embedding_report(
                true,
                saved,
                1,
                bytes,
                &[
                    ("inference_batches", batches as u64),
                    ("pending_metadata_bytes", metadata_bytes),
                ]
            ),
        );
        index.db().assert_count("vec_chunks", saved as i64);
        assert_eq!(index.hits("quokka"), 1);

        let retried = index.run(false, mock_loader);
        assert_eq!(
            printed_json_without_stage_timings(&retried),
            single_file_embedding_report(false, 1, 0, 20, &[])
        );
        index.db().assert_count("vec_chunks", saved as i64 + 1);
        assert_eq!(index.hits("quokka"), 1);
    }
}
