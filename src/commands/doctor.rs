use std::fmt::Display;
use std::path::{Path, PathBuf};

use anyhow::Result;
use rusqlite::Connection;

use crate::commands::{ReadIndex, resolve_db_path, try_load_embedder_cached_with};
use crate::db;
use crate::db::fix_orphan_embeddings;
use crate::embedding::EMBEDDING_DIMS;
use crate::envelope::{CommandOutput, Note};
use crate::error::{RecallError, download_error};
use crate::model::{self, DegradedReason, IndexIdentityError, download_and_verify_model};
use crate::runtime::info as cli_info;

mod report;
use report::{CheckStatus, DoctorCheck, render_doctor_report};

pub(crate) const FIX_ORPHAN_EMBEDDINGS: &str = "recall doctor --fix";
pub(crate) const FIX_ORPHAN_CHUNKS: &str = "recall rebuild";
const CORRUPT_DB_REMEDY: &str = "remove the database file and run `recall index`";
const MODEL_INDEX_REMEDY: &str =
    "select the matching --model-manifest and index, or build this model in a separate --db-path";
// why-not: this remedy keeps the file; the index may hold the only copy of a session whose log is gone
const UNREADABLE_IDENTITY_REMEDY: &str = "build this model in a separate --db-path";

fn could_not_run(e: impl Display) -> String {
    format!("check could not run: {e}")
}

fn db_check<T, E: Display>(
    result: Result<T, E>,
    remedy: &'static str,
    problem: impl FnOnce(T) -> Option<String>,
) -> CheckStatus {
    match result {
        Ok(value) => match problem(value) {
            Some(detail) => CheckStatus::Fail(detail, remedy),
            None => CheckStatus::Pass,
        },
        Err(e) => CheckStatus::Fail(could_not_run(e), CORRUPT_DB_REMEDY),
    }
}

fn db_checks(conn: &Connection) -> Vec<DoctorCheck> {
    let integrity = conn.query_row("PRAGMA quick_check", [], |r| r.get::<_, String>(0));
    let embeddings = db::count_orphan_embeddings(conn);
    let chunks = conn.query_row(
        "SELECT COUNT(*) FROM qa_chunks WHERE session_id NOT IN (SELECT session_id FROM sessions)",
        [],
        |r| r.get::<_, i64>(0),
    );
    vec![
        (
            "integrity",
            db_check(integrity, CORRUPT_DB_REMEDY, |result| {
                (result != "ok").then(|| format!("database corrupt: {result}"))
            }),
        ),
        (
            "orphan_embeddings",
            db_check(embeddings, FIX_ORPHAN_EMBEDDINGS, |n| {
                (n != 0).then(|| format!("{n} embedding(s) reference a missing chunk"))
            }),
        ),
        (
            "orphan_chunks",
            db_check(chunks, FIX_ORPHAN_CHUNKS, |n| {
                (n != 0).then(|| format!("{n} chunk(s) reference a missing session"))
            }),
        ),
    ]
}

fn open_failure_checks(e: impl Display) -> Vec<DoctorCheck> {
    vec![(
        "integrity",
        CheckStatus::Fail(format!("cannot open database: {e}"), CORRUPT_DB_REMEDY),
    )]
}

fn empty_index_check(path: &Path) -> DoctorCheck {
    (
        "index",
        CheckStatus::Fail(
            format!(
                "no index: database has never been indexed; recall cannot confirm this file ({}) was created by recall — verify the path if this is unexpected",
                path.display()
            ),
            "run `recall index`",
        ),
    )
}

fn check_model(host: &model::ModelHost<'_>) -> CheckStatus {
    let embedder = match try_load_embedder_cached_with(|| host.load_probing()) {
        Ok(e) => e,
        Err(reason @ DegradedReason::NotInstalled) => {
            return CheckStatus::Info(format!("{reason}; search runs FTS-only"));
        }
        Err(reason) => {
            return CheckStatus::Fail(
                format!("model not loadable: {reason}"),
                model::DOWNLOAD_COMMAND,
            );
        }
    };
    match embedder.embed_query("recall doctor probe") {
        Ok(v) if v.len() == EMBEDDING_DIMS => CheckStatus::Pass,
        Ok(v) => CheckStatus::Fail(
            format!("embedding width {} != expected {EMBEDDING_DIMS}", v.len()),
            model::DOWNLOAD_COMMAND,
        ),
        Err(e) => CheckStatus::Fail(format!("model embed failed: {e}"), model::DOWNLOAD_COMMAND),
    }
}

pub(crate) fn run_doctor(
    verbose: bool,
    fix: bool,
    db_path: &Option<PathBuf>,
) -> Result<CommandOutput> {
    run_doctor_in(verbose, fix, db_path, &model::HOST, || {
        download_and_verify_model().map_err(|e| download_error(&e))
    })
}

pub(crate) fn run_doctor_in(
    verbose: bool,
    fix: bool,
    db_path: &Option<PathBuf>,
    host: &model::ModelHost<'_>,
    recover_model: impl FnOnce() -> Result<(), RecallError>,
) -> Result<CommandOutput> {
    let path = resolve_db_path(db_path)?;

    if !path.exists() {
        cli_info(&format!("database not found at {}", path.display()));
        cli_info("run `recall index` to create the index.");
        return Ok(CommandOutput::with_notes(
            String::new(),
            serde_json::json!({
                "healthy": false,
                "checks": [],
                "repaired": null,
                "model_recovered": null,
                "model_recovery_retryable": null,
            }),
            true,
            vec![Note::shown("no index: run `recall index`")],
        ));
    }

    let mut orphan_repair = None;
    let mut recover_model = fix.then_some(recover_model);
    let (mut checks, snapshot) = match ReadIndex::open(&path) {
        Ok(index) => {
            let conn = &index.conn;
            let identity = model::check_index(conn, model::selected());
            let mut checks = match db::schema_state(conn) {
                Ok(db::SchemaState::Current) => {
                    if fix && identity.is_ok() {
                        orphan_repair = Some(
                            db::open_existing_db(&path)
                                .and_then(|writer| fix_orphan_embeddings(&writer)),
                        );
                    }
                    db_checks(conn)
                }
                Ok(db::SchemaState::Refused(reason)) => {
                    let (detail, remedy) = reason.guidance();
                    vec![("schema", CheckStatus::Fail(detail.to_owned(), remedy))]
                }
                Ok(db::SchemaState::Empty) => vec![empty_index_check(&path)],
                Err(e) => open_failure_checks(e),
            };
            let identity = match identity {
                Ok(()) => CheckStatus::Pass,
                Err(IndexIdentityError::Unreadable(e)) => {
                    CheckStatus::Fail(could_not_run(e), UNREADABLE_IDENTITY_REMEDY)
                }
                Err(e @ IndexIdentityError::Mismatch) => {
                    recover_model = None;
                    CheckStatus::Fail(e.to_string(), MODEL_INDEX_REMEDY)
                }
            };
            checks.push(("model_identity", identity));
            (checks, Some(index.snapshot))
        }
        Err(e) => (open_failure_checks(e), None),
    };
    let mut model_check = check_model(host);
    let model_recovery = recover_model
        .filter(|_| !matches!(model_check, CheckStatus::Pass))
        .map(|recover_model| {
            recover_model()?;
            model_check = check_model(host);
            match model_check {
                CheckStatus::Pass => Ok(()),
                _ => Err(RecallError::Internal(
                    "re-fetched model still fails its probe".to_owned(),
                )),
            }
        });
    checks.push(("model", model_check));

    let output = render_doctor_report(
        verbose,
        &path,
        &checks,
        orphan_repair.as_ref(),
        model_recovery.as_ref(),
    );
    Ok(match snapshot {
        Some(snapshot) => snapshot.finish(output),
        None => output,
    })
}

#[cfg(test)]
mod tests;
