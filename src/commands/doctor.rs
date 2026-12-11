use std::fmt::Display;
use std::path::Path;

use anyhow::Result;
use rusqlite::Connection;

use crate::commands::{ReadIndex, report_missing_index, report_model_load};
use crate::db;
use crate::db::fix_orphan_embeddings;
use crate::embedding::EMBEDDING_DIMS;
use crate::envelope::CommandOutput;
use crate::error::RecallError;
use crate::model::{self, DegradedReason, IndexIdentityError};
use crate::runtime::info;

mod gate;
mod report;
use gate::{Identity, IndexAccess, Plan};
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

fn db_checks(conn: &Connection) -> Vec<DoctorCheck> {
    let integrity = db::read_scalar::<String>(conn, "PRAGMA quick_check", [])
        .map(|result| (result != "ok").then(|| format!("database corrupt: {result}")));
    let count = |from: &str, description| {
        db::read_scalar::<i64>(conn, &format!("SELECT COUNT(*) {from}"), [])
            .map(|n| (n != 0).then(|| format!("{n} {description}")))
    };
    [
        ("integrity", CORRUPT_DB_REMEDY, integrity),
        (
            "orphan_embeddings",
            FIX_ORPHAN_EMBEDDINGS,
            count(
                db::ORPHAN_EMBEDDINGS,
                "embedding(s) reference a missing chunk",
            ),
        ),
        (
            "orphan_chunks",
            FIX_ORPHAN_CHUNKS,
            count(
                "FROM qa_chunks c WHERE NOT EXISTS
                 (SELECT 1 FROM sessions s WHERE s.session_id = c.session_id)",
                "chunk(s) reference a missing session",
            ),
        ),
    ]
    .map(|(name, remedy, result)| {
        let status = match result {
            Ok(None) => CheckStatus::Pass,
            Ok(Some(detail)) => CheckStatus::Fail(detail, remedy),
            Err(e) => CheckStatus::Fail(could_not_run(e), CORRUPT_DB_REMEDY),
        };
        (name, status)
    })
    .into()
}

fn open_failure_checks(e: impl Display) -> Vec<DoctorCheck> {
    vec![(
        "integrity",
        CheckStatus::Fail(format!("cannot open database: {e}"), CORRUPT_DB_REMEDY),
    )]
}

fn check_model(host: &model::ModelHost<'_>) -> CheckStatus {
    let failure = match report_model_load(host.load_rehashing(), info) {
        Err(reason @ DegradedReason::NotInstalled) => {
            return CheckStatus::Info(format!("{reason}; search runs FTS-only"));
        }
        Err(reason) => format!("model not loadable: {reason}"),
        Ok(embedder) => match embedder.embed_query("recall doctor probe") {
            Ok(v) if v.len() == EMBEDDING_DIMS => return CheckStatus::Pass,
            Ok(v) => format!("embedding width {} != expected {EMBEDDING_DIMS}", v.len()),
            Err(e) => format!("model embed failed: {e}"),
        },
    };
    CheckStatus::Fail(failure, model::DOWNLOAD_COMMAND)
}

pub(crate) fn run_doctor(
    verbose: bool,
    fix: bool,
    path: &Path,
    host: &model::ModelHost<'_>,
    recover_model: impl FnOnce() -> Result<(), RecallError>,
) -> Result<CommandOutput> {
    if !path.exists() {
        report_missing_index(path);
        return render_doctor_report(verbose, path, &[], None, None, None);
    }

    let mut orphan_repair = None;
    let (mut checks, stale_note, plan) = match ReadIndex::open(path) {
        Ok(index) => {
            let conn = &index.conn;
            let identity = model::check_index(conn, &model::selected().identity());
            let schema = db::schema_state(conn);
            let plan = Plan::for_index(
                fix,
                IndexAccess::Opened {
                    schema_current: matches!(schema, Ok(db::SchemaState::Current)),
                    identity: match identity {
                        Ok(()) => Identity::MatchesOrUnbound,
                        Err(IndexIdentityError::Unreadable(_)) => Identity::Unreadable,
                        Err(IndexIdentityError::Mismatch) => Identity::Mismatch,
                    },
                },
            );
            let mut checks = match schema {
                Ok(db::SchemaState::Current) => {
                    orphan_repair = plan.repair_orphans.then(|| {
                        db::open_existing_db(path).and_then(|writer| fix_orphan_embeddings(&writer))
                    });
                    db_checks(conn)
                }
                Ok(db::SchemaState::Refused(reason)) => {
                    let (detail, remedy) = reason.guidance();
                    vec![("schema", CheckStatus::Fail(detail.to_owned(), remedy))]
                }
                Ok(db::SchemaState::Empty) => vec![(
                    "index",
                    CheckStatus::Fail(
                        format!(
                            "no index: database has never been indexed; recall cannot confirm this file ({}) was created by recall — verify the path if this is unexpected",
                            path.display()
                        ),
                        "run `recall index`",
                    ),
                )],
                Err(e) => open_failure_checks(e),
            };
            let identity = match identity {
                Ok(()) => CheckStatus::Pass,
                Err(IndexIdentityError::Unreadable(e)) => {
                    CheckStatus::Fail(could_not_run(e), UNREADABLE_IDENTITY_REMEDY)
                }
                Err(e @ IndexIdentityError::Mismatch) => {
                    CheckStatus::Fail(e.to_string(), MODEL_INDEX_REMEDY)
                }
            };
            checks.push(("model_identity", identity));
            (checks, index.stale_note, plan)
        }
        Err(e) => (
            open_failure_checks(e),
            None,
            Plan::for_index(fix, IndexAccess::Unopenable),
        ),
    };
    let mut model_check = check_model(host);
    let model_recovery = plan
        .recovers_model(matches!(model_check, CheckStatus::Pass))
        .then(|| {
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

    render_doctor_report(
        verbose,
        path,
        &checks,
        orphan_repair.as_ref(),
        model_recovery.as_ref(),
        stale_note,
    )
}

#[cfg(test)]
mod tests;
