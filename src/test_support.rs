#[path = "../tests/support/index_counts.rs"]
pub(crate) mod counts;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rusqlite::Connection;

use crate::commands::open_or_create_db;
use crate::commands::search::SearchArgs;
use crate::embedding::Embed;
use crate::envelope::{CommandOutput, render_json_success};
use crate::model::DegradedReason;
use crate::{db, embedder};

pub(crate) const LOG_THAT_EDITS_A_FILE: &str = concat!(
    r#"{"type":"user","cwd":"/proj","message":{"role":"user","content":"edit it"}}"#,
    "\n",
    r#"{"type":"assistant","cwd":"/proj","message":{"role":"assistant","content":[{"type":"text","text":"editing"},{"type":"tool_use","id":"t1","name":"Edit","input":{"file_path":"/proj/edited.rs","old_string":"x","new_string":"y"}}]}}"#,
    "\n",
);

pub(crate) fn vec_chunk_count(conn: &Connection) -> i64 {
    conn.query_row("SELECT COUNT(*) FROM vec_chunks", [], |r| r.get(0))
        .unwrap()
}

pub(crate) fn mock_loader() -> Result<Arc<dyn Embed>, DegradedReason> {
    Ok(Arc::new(embedder::MockEmbedder::new()) as Arc<dyn Embed>)
}

pub(crate) fn command_index(seed: impl FnOnce(&Connection)) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recall.db");
    seed(&open_or_create_db(&path).unwrap());
    (dir, path)
}

pub(crate) fn seed_healthy_index(conn: &Connection) {
    db::seed_session(conn, "s1");
    db::seed_chunk(conn, 1, "healthy chunk");
    let emb = embedder::MockEmbedder::deterministic_vector("healthy chunk");
    conn.execute(
        "INSERT INTO vec_chunks (embedding, chunk_id, sub_idx) VALUES (vec_int8(?1), 1, 0)",
        rusqlite::params![embedder::quantize_int8(&emb)],
    )
    .unwrap();
}

pub(crate) fn bare_empty_db(dir: &Path) -> PathBuf {
    let db_path = dir.join("recall.db");
    drop(rusqlite::Connection::open(&db_path).unwrap());
    db_path
}

pub(crate) fn search_command(query: &str) -> SearchArgs {
    SearchArgs {
        query: Some(query.to_owned()),
        project: None,
        days: None,
        source: None,
        file: None,
        limit: 10,
        exclude_current: false,
        include_current: false,
        only_current: false,
        include_automated: false,
    }
}

pub(crate) fn printed_envelope(out: &CommandOutput) -> serde_json::Value {
    serde_json::from_str(&render_json_success(out)).unwrap()
}

pub(crate) fn assert_healthy_chunk_result(out: &CommandOutput) {
    assert_eq!(
        out.markdown,
        concat!(
            "Found 1 sessions:\n",
            "\n",
            "[1] 1970-01-01 | slug | p [claude]\n",
            "    /p\n",
            "    ID: s1\n",
            "    > healthy chunk\n",
            "    inspect: recall show s1 --chunk 1 --window 3\n",
            "\n",
        )
    );
    assert_eq!(
        printed_envelope(out),
        serde_json::json!({
            "data": {
                "results": [{
                    "chunk": 1,
                    "excerpt": "healthy chunk",
                    "inspect": "recall show s1 --chunk 1 --window 3",
                    "project": "/p",
                    "session_id": "s1",
                    "slug": "slug",
                    "source": "claude",
                    "timestamp": 0,
                }],
            },
            "degraded": false,
            "notes": [],
        })
    );
}
