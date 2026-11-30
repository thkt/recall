use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::embedding::Embed;
use crate::fts_query::keyword_query;
use anyhow::{Context, Result};
use rusqlite::Connection;
use rusqlite::OptionalExtension;
use tracing::warn;

use crate::db::{VectorStorage, table_def, vector_storage};
use crate::embedder::{f32_as_bytes, quantize_int8};
use crate::error::RecallError;
use crate::hybrid::{self, MAX_RECENCY_FACTOR, rrf_merge_sessions};
use crate::model;
use crate::parser::{SessionData, Source};

pub(crate) mod filter;

mod excerpt;
mod message_sessions;

use filter::{FilteredSessions, Scope, anon_placeholders};
use message_sessions::{MessageSessions, TextHits};

pub(crate) const MAX_LIMIT: u16 = 100;
const VEC_CANDIDATE_COUNT: usize = 3 * MAX_LIMIT as usize;
const SQLITE_VEC_VEC0_K_MAX: usize = 4096;
const _: () = assert!(VEC_CANDIDATE_COUNT <= SQLITE_VEC_VEC0_K_MAX);

pub struct SearchResult {
    pub session: SessionData,
    pub excerpt: String,
    pub chunk_id: Option<i64>,
}

pub struct SearchOutcome {
    pub results: Vec<SearchResult>,
    pub vec_degraded: bool,
    pub results_incomplete: bool,
}

impl SearchOutcome {
    fn nominal(results: Vec<SearchResult>) -> Self {
        Self {
            results,
            vec_degraded: false,
            results_incomplete: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CurrentSession {
    #[default]
    Ignore,
    Exclude(String),
    Only(String),
}

#[derive(Clone)]
pub struct SearchOptions {
    pub project: Option<String>,
    pub days: Option<i64>,
    pub source: Option<Source>,
    pub file: Option<String>,
    pub limit: usize,
    pub current: CurrentSession,
    pub include_automated: bool,
    pub now_ms: Option<i64>,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            project: None,
            days: None,
            source: None,
            file: None,
            limit: 10,
            current: CurrentSession::Ignore,
            include_automated: false,
            now_ms: None,
        }
    }
}

fn candidate_query_error(err: &rusqlite::Error) -> anyhow::Error {
    if is_fts5_query_syntax_error(err) {
        RecallError::QuerySyntax(format!(
            "Invalid search query: {err}. Use words, \"quoted phrases\", or AND/OR/NOT operators."
        ))
    } else {
        RecallError::DataError(format!("Search failed: {err}"))
    }
    .into()
}

fn is_fts5_query_syntax_error(err: &rusqlite::Error) -> bool {
    matches!(
        err,
        rusqlite::Error::SqliteFailure(e, Some(msg))
            if e.code == rusqlite::ErrorCode::Unknown && msg.starts_with("fts5")
    )
}

enum DecodedSession {
    Known(SessionData),
    UnknownSource {
        session_id: String,
        timestamp: Option<i64>,
    },
}

fn decode_session(row: &rusqlite::Row) -> rusqlite::Result<Option<SessionData>> {
    Ok(match decode_session_at(row, 0)? {
        DecodedSession::Known(session) => Some(session),
        DecodedSession::UnknownSource { .. } => None,
    })
}

fn decode_session_at(row: &rusqlite::Row, first_column: usize) -> rusqlite::Result<DecodedSession> {
    let session_id: String = row.get(first_column)?;
    let source_str: String = row.get(first_column + 1)?;
    let timestamp = row.get(first_column + 5)?;
    let Some(source) = Source::from_db(&source_str) else {
        return Ok(DecodedSession::UnknownSource {
            session_id,
            timestamp,
        });
    };
    Ok(DecodedSession::Known(SessionData {
        session_id,
        source,
        file_path: row.get(first_column + 2)?,
        project: row.get(first_column + 3)?,
        slug: row.get(first_column + 4)?,
        timestamp,
    }))
}

type KeywordRow = (String, f64, rusqlite::Result<Option<DecodedSession>>);

fn filtered_keyword_rows(
    conn: &Connection,
    hits: &TextHits,
    opts: &SearchOptions,
    now_ms: i64,
) -> Result<Vec<rusqlite::Result<KeywordRow>>> {
    let filtered = FilteredSessions::from_hits(
        "j.value AS session_id, s.session_id, s.source, s.file_path, s.project, s.slug, s.timestamp",
        " LEFT JOIN sessions s ON s.session_id = j.value",
        &hits.session_ids(),
        opts,
        now_ms,
        Scope::Results,
    );
    let mut stmt = conn
        .prepare(&filtered.sql)
        .context("Failed to prepare search query")?;
    let mut rows: Vec<rusqlite::Result<KeywordRow>> = stmt
        .query_map(rusqlite::params_from_iter(filtered.params.iter()), |row| {
            let session_id: String = row.get(0)?;
            let rank = hits.sessions[&session_id].rank;
            let session = match row.get::<_, Option<String>>(1)? {
                Some(_) => decode_session_at(row, 1).map(Some),
                None => Ok(None),
            };
            Ok((session_id, rank, session))
        })
        .context("Search query failed")?
        .collect();
    rows.sort_by(|a, b| match (a, b) {
        (Ok(a), Ok(b)) => a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)),
        _ => a.is_err().cmp(&b.is_err()),
    });
    Ok(rows)
}

enum Candidate {
    Readable(SessionData),
    Skipped { best_factor: f64 },
}

#[derive(Default)]
struct KeywordSessions {
    hits: TextHits,
    order: Vec<(String, f64)>,
    candidates: HashMap<String, Candidate>,
    unreadable_rows: bool,
}

fn find_keyword_sessions(
    conn: &Connection,
    message_sessions: &MessageSessions,
    opts: &SearchOptions,
    fts_query: &str,
    now_ms: i64,
) -> Result<KeywordSessions> {
    let mut hits = message_sessions.matches(conn, fts_query);
    let mut first_error = hits.first_error.take();
    let mut row_errors = hits.errors;
    let not_text_ids = hits.not_text_ids;
    let rows = filtered_keyword_rows(conn, &hits, opts, now_ms)?;

    let mut order = Vec::new();
    let mut candidates = HashMap::new();
    let (mut missing_row, mut unknown_source, mut unreadable_metadata) = (0, 0, 0);
    let mut first_metadata_error = None;
    for r in rows {
        match r {
            Ok((session_id, best_rank, session)) => {
                order.push((session_id.clone(), best_rank));
                let best_factor = match session {
                    Ok(Some(DecodedSession::Known(session))) => {
                        candidates.insert(session_id, Candidate::Readable(session));
                        continue;
                    }
                    Ok(Some(DecodedSession::UnknownSource { timestamp, .. })) => {
                        unknown_source += 1;
                        hybrid::recency_factor(now_ms, timestamp)
                    }
                    Ok(None) => {
                        missing_row += 1;
                        MAX_RECENCY_FACTOR
                    }
                    Err(e) => {
                        first_metadata_error.get_or_insert(e);
                        unreadable_metadata += 1;
                        MAX_RECENCY_FACTOR
                    }
                };
                candidates.insert(session_id, Candidate::Skipped { best_factor });
            }
            Err(e) => {
                first_error.get_or_insert(e);
                row_errors += 1;
            }
        }
    }
    if let Some(err) = first_error {
        if order.is_empty() {
            return Err(candidate_query_error(&err));
        }
        warn!(row_errors, %err, "rows skipped during search");
    }
    if not_text_ids > 0 {
        warn!(
            not_text_ids,
            "matches whose session id is not UTF-8 text skipped"
        );
    }
    // why-not: a warn line per skipped session would repeat on every search, since every match is read.
    if missing_row + unknown_source + unreadable_metadata > 0 {
        let first_error = first_metadata_error
            .map(|e| e.to_string())
            .unwrap_or_default();
        warn!(
            missing_row,
            unknown_source, unreadable_metadata, first_error, "matching sessions skipped"
        );
    }
    Ok(KeywordSessions {
        hits,
        order,
        candidates,
        unreadable_rows: row_errors > 0 || not_text_ids > 0,
    })
}

fn fetch_vector_metadata(
    conn: &Connection,
    session_ids: &[&str],
    candidates: &mut HashMap<String, Candidate>,
    now_ms: i64,
) -> Result<()> {
    if session_ids.is_empty() {
        return Ok(());
    }
    let placeholders = anon_placeholders(session_ids.len());
    let sql = format!(
        "SELECT session_id, source, file_path, project, slug, timestamp \
         FROM sessions WHERE session_id IN ({placeholders})"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(session_ids), |row| {
        decode_session_at(row, 0)
    })?;

    let mut unknown_source = 0;
    let mut db_errors = 0;
    for r in rows {
        match r {
            Ok(DecodedSession::Known(session)) => {
                candidates.insert(session.session_id.clone(), Candidate::Readable(session));
            }
            Ok(DecodedSession::UnknownSource {
                session_id,
                timestamp,
            }) => {
                unknown_source += 1;
                candidates.insert(
                    session_id,
                    Candidate::Skipped {
                        best_factor: hybrid::recency_factor(now_ms, timestamp),
                    },
                );
            }
            Err(e) => {
                if db_errors == 0 {
                    warn!(error = %e, "metadata query error");
                }
                db_errors += 1;
            }
        }
    }
    if db_errors > 1 {
        warn!(db_errors, "metadata rows failed");
    }
    if unknown_source > 0 {
        warn!(unknown_source, "vector matches skipped");
    }
    Ok(())
}

fn resolve_now_ms(opts: &SearchOptions) -> Result<i64> {
    match opts.now_ms {
        Some(ms) => Ok(ms),
        None => i64::try_from(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .context("system clock before UNIX epoch")?
                .as_millis(),
        )
        .context("timestamp overflow"),
    }
}

fn stored_vector_storage(conn: &Connection) -> Result<Option<VectorStorage>> {
    let has_data = conn
        .query_row("SELECT 1 FROM vec_chunks LIMIT 1", [], |_| Ok(()))
        .optional()
        .context("Failed to probe vec_chunks for embeddings")?
        .is_some();
    if !has_data {
        return Ok(None);
    }
    Ok(Some(vector_storage(conn)?))
}

struct VecHit {
    session_id: String,
    chunk_id: i64,
    distance: f64,
}

fn vec_search(
    conn: &Connection,
    storage: VectorStorage,
    embedding: &[f32],
    opts: &SearchOptions,
    now_ms: i64,
) -> Result<Vec<VecHit>> {
    let (embedding_bytes, query_vector): (Vec<u8>, &str) = match storage {
        VectorStorage::Float32 => (f32_as_bytes(embedding).to_vec(), "?"),
        VectorStorage::Int8 => (quantize_int8(embedding), "vec_int8(?)"),
    };

    let sql = format!(
        "SELECT c.session_id, c.id, v.distance AS d, row_number() OVER ( \
         PARTITION BY c.session_id ORDER BY v.distance, c.id) AS n \
         FROM qa_chunks c \
         JOIN ( \
             SELECT chunk_id, distance FROM vec_chunks \
             WHERE embedding MATCH {query_vector} \
             ORDER BY distance \
             LIMIT ? \
         ) v ON c.id = v.chunk_id \
         WHERE 1 = 1",
    );
    let mut candidates = FilteredSessions {
        sql,
        params: vec![embedding_bytes.into(), (VEC_CANDIDATE_COUNT as i64).into()],
    };
    candidates.append_search_filters("c.session_id", opts, now_ms, Scope::Results);
    let FilteredSessions { sql, params } = candidates;
    let sql = format!("SELECT session_id, id, d FROM ({sql}) WHERE n = 1 ORDER BY d, session_id");

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(&params), |row| {
        Ok(VecHit {
            session_id: row.get(0)?,
            chunk_id: row.get(1)?,
            distance: row.get(2)?,
        })
    })?;

    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

fn query_vectors(
    conn: &Connection,
    embedder: &dyn Embed,
    text: &str,
    opts: &SearchOptions,
    now_ms: i64,
) -> Result<Option<Vec<VecHit>>> {
    let Some(storage) = stored_vector_storage(conn).inspect_err(|e| {
        warn!(error = %e, "vec_chunks probe failed, using text search only");
    })?
    else {
        return Ok(None);
    };
    model::timed("query embedding", || embedder.embed_query(text))
        .map_err(anyhow::Error::from)
        .and_then(|v| vec_search(conn, storage, &v, opts, now_ms))
        .inspect_err(|e| warn!(error = %e, "vector search failed, using text search only"))
        .map(Some)
}

fn drop_vec_only_sessions_matching_not(
    conn: &Connection,
    message_sessions: &MessageSessions,
    not_operands: &[String],
    keyword: &HashMap<String, Candidate>,
    merged: &mut Vec<(String, f64)>,
) -> bool {
    if not_operands.is_empty() || merged.iter().all(|(id, _)| keyword.contains_key(id)) {
        return false;
    }
    let matches = message_sessions.matches(conn, &not_operands.join(" OR "));
    if let Some(error) = matches.first_error {
        warn!(%error, "NOT filter on vector results failed, using text search only");
        merged.retain(|(id, _)| keyword.contains_key(id));
        return true;
    }
    merged.retain(|(id, _)| keyword.contains_key(id) || !matches.sessions.contains_key(id));
    false
}

pub fn count_excluded_automated(
    conn: &Connection,
    query: Option<&str>,
    opts: &SearchOptions,
) -> Result<usize> {
    if opts.include_automated {
        return Ok(0);
    }
    let snapshot = conn.unchecked_transaction()?;
    let conn: &Connection = &snapshot;
    let now_ms = resolve_now_ms(opts)?;
    let FilteredSessions { sql, params } = match query {
        Some(query) => {
            let Some(fts_query) = keyword_query(conn, query)?.and_then(|k| k.match_query) else {
                return Ok(0);
            };
            let matched = MessageSessions::load(conn)?.matches(conn, &fts_query);
            if let Some(e) = matched.first_error {
                return Err(e.into());
            }
            FilteredSessions::from_hits(
                "COUNT(*)",
                "",
                &matched.session_ids(),
                opts,
                now_ms,
                Scope::ExcludedAutomated,
            )
        }
        None if opts.file.is_some() => {
            FilteredSessions::from_index("COUNT(*)", opts, now_ms, Scope::ExcludedAutomated)
        }
        None => return Ok(0),
    };
    let count: i64 = conn.query_row(&sql, rusqlite::params_from_iter(params.iter()), |r| {
        r.get(0)
    })?;
    Ok(usize::try_from(count).unwrap_or(0))
}

#[cfg(test)]
pub fn search(conn: &Connection, query: &str, opts: &SearchOptions) -> Result<Vec<SearchResult>> {
    Ok(search_with_embedder(conn, query, opts, None)?.results)
}

#[cfg(test)]
pub fn search_with_embedder<'q>(
    conn: &Connection,
    query: impl Into<Option<&'q str>>,
    opts: &SearchOptions,
    embedder: Option<&dyn Embed>,
) -> Result<SearchOutcome> {
    search_awaiting_embedder(conn, query.into(), opts, || embedder, || {})
}

pub fn search_awaiting_embedder<'e>(
    conn: &Connection,
    query: Option<&str>,
    opts: &SearchOptions,
    await_embedder: impl FnOnce() -> Option<&'e dyn Embed>,
    before_keyword_search: impl FnOnce(),
) -> Result<SearchOutcome> {
    if opts.limit == 0 {
        return Ok(SearchOutcome::nominal(Vec::new()));
    }
    let snapshot = conn.unchecked_transaction()?;
    let conn: &Connection = &snapshot;

    if opts.file.is_some() && table_def(conn, "session_files")?.is_none() {
        return Err(RecallError::DataError(
            "`--file` needs the scanned-files index; run `recall index` once to record it."
                .to_owned(),
        )
        .into());
    }

    let now_ms = resolve_now_ms(opts)?;

    let Some(query) = query else {
        return file_list_outcome(conn, opts, now_ms);
    };
    let Some(keyword) = keyword_query(conn, query)? else {
        return Ok(SearchOutcome::nominal(Vec::new()));
    };
    let fts_query = keyword.match_query.as_deref();
    let (message_sessions, found) = model::timed("keyword search", || -> Result<_> {
        let message_sessions = MessageSessions::load(conn)?;
        before_keyword_search();
        let found = match fts_query {
            Some(q) => find_keyword_sessions(conn, &message_sessions, opts, q, now_ms)?,
            None => KeywordSessions::default(),
        };
        Ok((message_sessions, found))
    })?;

    let vectors = match await_embedder() {
        Some(embedder) => query_vectors(conn, embedder, &keyword.embed_text, opts, now_ms),
        None => Ok(None),
    };
    let KeywordSessions {
        hits,
        order,
        mut candidates,
        unreadable_rows,
    } = found;
    let mut vec_degraded = vectors.is_err();
    let mut vec_chunks = HashMap::new();
    let (scores, ranking) = match vectors {
        Ok(Some(vectors)) => {
            let mut fused = rrf_merge_sessions(
                order.iter().map(|(id, rank)| (id.as_str(), *rank)),
                vectors.iter().map(|v| (v.session_id.as_str(), v.distance)),
            );
            vec_degraded = drop_vec_only_sessions_matching_not(
                conn,
                &message_sessions,
                &keyword.not_operands,
                &candidates,
                &mut fused,
            );
            let vector_only: Vec<_> = fused
                .iter()
                .map(|(id, _)| id.as_str())
                .filter(|id| !candidates.contains_key(*id))
                .collect();
            fetch_vector_metadata(conn, &vector_only, &mut candidates, now_ms)?;
            vec_chunks = vectors
                .into_iter()
                .map(|v| (v.session_id, v.chunk_id))
                .collect();
            (fused, hybrid::Ranking::Fused)
        }
        Ok(None) | Err(_) => {
            let scores = order
                .into_iter()
                .map(|(id, rank)| {
                    debug_assert!(rank < 0.0, "expected a negative FTS bm25 rank");
                    (id, -rank)
                })
                .collect();
            (scores, hybrid::Ranking::Keyword)
        }
    };
    let (sessions, results_incomplete) = ranked_sessions(
        scores,
        candidates,
        ranking,
        opts.limit,
        now_ms,
        unreadable_rows,
    );
    Ok(SearchOutcome {
        results: excerpt::fetch_chunks(conn, fts_query, &hits, sessions, &vec_chunks)?,
        vec_degraded,
        results_incomplete,
    })
}

fn ranked_sessions(
    scores: Vec<(String, f64)>,
    mut candidates: HashMap<String, Candidate>,
    ranking: hybrid::Ranking,
    limit: usize,
    now_ms: i64,
    unreadable_rows: bool,
) -> (Vec<SessionData>, bool) {
    let mut readable = Vec::new();
    let mut best_skipped: Option<f64> = None;
    for (id, score) in scores {
        let factor = match candidates.remove(&id) {
            Some(Candidate::Readable(session)) => {
                readable.push((session, score));
                continue;
            }
            Some(Candidate::Skipped { best_factor }) => best_factor,
            None => MAX_RECENCY_FACTOR,
        };
        let bound = score * factor;
        best_skipped = Some(best_skipped.map_or(bound, |best| best.max(bound)));
    }
    ranking.apply_recency(
        &mut readable,
        |s| (s.session_id.as_str(), s.timestamp),
        now_ms,
    );
    let results_incomplete = unreadable_rows
        || best_skipped
            .is_some_and(|best| readable.get(limit - 1).is_none_or(|(_, cut)| best >= *cut));
    let sessions = readable.into_iter().take(limit).map(|(s, _)| s).collect();
    (sessions, results_incomplete)
}

fn file_list_outcome(
    conn: &Connection,
    opts: &SearchOptions,
    now_ms: i64,
) -> Result<SearchOutcome> {
    let FilteredSessions { mut sql, params } = FilteredSessions::from_index(
        "s.session_id, s.source, s.file_path, s.project, s.slug, s.timestamp",
        opts,
        now_ms,
        Scope::Results,
    );
    sql.push_str(" ORDER BY s.timestamp DESC, s.session_id");

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(params.iter()), decode_session)?;

    let mut results = Vec::new();
    let mut skipped = 0;
    let mut first_error = None;
    for r in rows {
        if results.len() >= opts.limit {
            break;
        }
        match r {
            Ok(Some(session)) => results.push(SearchResult {
                session,
                excerpt: String::new(),
                chunk_id: None,
            }),
            Ok(None) => skipped += 1,
            Err(e) => {
                if first_error.is_none() {
                    first_error = Some(e.to_string());
                }
                skipped += 1;
            }
        }
    }
    if skipped > 0 {
        let err_msg = first_error.as_deref().unwrap_or("unknown source");
        warn!(skipped, err_msg, "rows dropped in --file list");
    }
    Ok(SearchOutcome {
        results,
        vec_degraded: false,
        results_incomplete: skipped > 0,
    })
}

#[cfg(test)]
mod range_tests;
#[cfg(test)]
mod tests;
