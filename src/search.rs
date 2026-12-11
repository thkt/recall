use std::collections::HashMap;
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::embedding::{Embed, EmbedError};
use crate::fts_query::keyword_query;
use anyhow::{Context, Result};
use clap::builder::TypedValueParser as _;
use itertools::{Either, Itertools};
use rusqlite::Connection;
use tracing::warn;

use crate::db::{json_ids, read_rows, read_scalar, table_def, vector_storage};
use crate::error::RecallError;
use crate::model;
use crate::parser::{SessionData, Source};

pub(crate) mod filter;

mod excerpt;
mod hybrid;
mod message_sessions;

use filter::Scope;
use hybrid::{FusedScores, MAX_RECENCY_FACTOR, rrf_merge_sessions};
use message_sessions::{MessageSessions, TextHits};

pub(crate) const MAX_LIMIT: u16 = 100;
const VEC_CANDIDATE_COUNT: usize = 3 * MAX_LIMIT as usize;
const SQLITE_VEC_VEC0_K_MAX: usize = 4096;
const _: () = assert!(VEC_CANDIDATE_COUNT <= SQLITE_VEC_VEC0_K_MAX);

#[cfg_attr(test, derive(Debug, PartialEq))]
pub struct SearchResult {
    pub session: SessionData,
    pub excerpt: String,
    pub chunk_id: Option<i64>,
}

#[cfg_attr(test, derive(Debug, PartialEq))]
#[derive(Default)]
pub struct SearchOutcome {
    pub results: Vec<SearchResult>,
    pub vec_degraded: bool,
    pub results_incomplete: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CurrentSession {
    #[default]
    Ignore,
    Exclude(String),
    Only(String),
}

const DEFAULT_LIMIT: usize = 10;

#[derive(Clone, Debug, clap::Parser)]
#[group(skip)]
pub struct SearchOptions {
    /// Filter by project path (prefix match)
    #[arg(long)]
    pub project: Option<String>,

    /// Only sessions from last N days
    #[arg(long, value_parser = clap::value_parser!(i64).range(1..))]
    pub days: Option<i64>,

    /// Filter by source
    #[arg(long, value_enum)]
    pub source: Option<Source>,

    /// Restrict to sessions that touched this file (exact path, or a
    /// basename / tail sub-path suffix). While Codex file extraction is
    /// unsupported, Codex sessions record no files and are never matched.
    #[arg(long)]
    pub file: Option<String>,

    /// Max results (1..=100)
    #[arg(long, default_value_t = DEFAULT_LIMIT, value_parser = clap::value_parser!(u16).range(1..=i64::from(MAX_LIMIT)).map(usize::from))]
    pub limit: usize,

    #[arg(skip)]
    pub current: CurrentSession,
    #[arg(
        long,
        display_order = 8,
        help = "Include sessions classified automated (hook/script/agent-generated). Default excludes them"
    )]
    pub include_automated: bool,
    #[arg(skip)]
    pub now_ms: Option<i64>,
}

#[cfg(test)]
impl Default for SearchOptions {
    fn default() -> Self {
        use clap::Parser;
        Self::parse_from(["search"])
    }
}

fn candidate_query_error(err: &rusqlite::Error) -> RecallError {
    match err {
        rusqlite::Error::SqliteFailure(e, Some(msg))
            if e.code == rusqlite::ErrorCode::Unknown && msg.starts_with("fts5") =>
        {
            RecallError::QuerySyntax(format!(
                "Invalid search query: {err}. Use words, \"quoted phrases\", or AND/OR/NOT operators."
            ))
        }
        _ => RecallError::DataError(format!("Search failed: {err}")),
    }
}

enum DecodedSession {
    Known(SessionData),
    UnknownSource { timestamp: Option<i64> },
}

fn decode_session_at(
    row: &rusqlite::Row,
    first_column: usize,
    session_id: String,
) -> rusqlite::Result<DecodedSession> {
    let source_str: String = row.get(first_column + 1)?;
    let timestamp = row.get(first_column + 5)?;
    let Some(source) = Source::from_db(&source_str) else {
        return Ok(DecodedSession::UnknownSource { timestamp });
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

#[derive(Default)]
struct KeywordSessions {
    ranks: Vec<(Rc<str>, f64)>,
    hits: TextHits,
    candidates: HashMap<Rc<str>, DecodedSession>,
}

fn earlier_keyword_hit<K: Ord>(rank: f64, key: &K, prior_rank: f64, prior_key: &K) -> bool {
    rank.total_cmp(&prior_rank)
        .then_with(|| key.cmp(prior_key))
        .is_lt()
}

fn find_keyword_sessions(
    conn: &Connection,
    message_sessions: &MessageSessions,
    opts: &SearchOptions,
    fts_query: &str,
    now_ms: i64,
) -> Result<KeywordSessions> {
    let mut found = KeywordSessions {
        hits: message_sessions.matches(conn, fts_query),
        ..Default::default()
    };
    let hits = &mut found.hits;
    let (sql, params) = opts.sessions_query(Some(hits.session_ids_json()), now_ms, Scope::Results);
    let mut stmt = conn
        .prepare(&sql)
        .context("Failed to prepare search query")?;
    let rows = stmt
        .query_map(rusqlite::params_from_iter(params), |row| {
            let id: Rc<str> = row.get(0)?;
            let stored_id: Option<String> = row.get(1)?;
            Ok((id, stored_id.map(|id| decode_session_at(row, 1, id))))
        })
        .context("Search query failed")?;
    let (mut missing_row, mut unknown_source, mut unreadable_metadata) = (0, 0, 0);
    let mut first_metadata_error = None;
    for row in rows {
        let (id, metadata) = match row {
            Ok(row) => row,
            Err(e) => {
                hits.record_error(e);
                continue;
            }
        };
        let rank = hits.sessions[id.as_ref()].rank;
        found.ranks.push((id.clone(), rank));
        match metadata {
            Some(Ok(decoded)) => {
                unknown_source +=
                    usize::from(matches!(decoded, DecodedSession::UnknownSource { .. }));
                found.candidates.insert(id, decoded);
                continue;
            }
            Some(Err(error)) => {
                unreadable_metadata += 1;
                if first_metadata_error
                    .as_ref()
                    .is_none_or(|(prior_rank, prior, _)| {
                        earlier_keyword_hit(rank, &id, *prior_rank, prior)
                    })
                {
                    first_metadata_error = Some((rank, id.clone(), error));
                }
            }
            None => missing_row += 1,
        }
        found.candidates.remove(&id);
    }
    if let Some(err) = &hits.first_error {
        if found.ranks.is_empty() {
            return Err(candidate_query_error(err).into());
        }
        warn!(row_errors = hits.errors, %err, "rows skipped during search");
    }
    if hits.not_text_ids > 0 {
        warn!(
            not_text_ids = hits.not_text_ids,
            "matches whose session id is not UTF-8 text skipped"
        );
    }
    if missing_row + unknown_source + unreadable_metadata > 0 {
        warn!(
            missing_row,
            unknown_source,
            unreadable_metadata,
            first_error = first_metadata_error
                .map(|(_, _, e)| e.to_string())
                .unwrap_or_default(),
            "matching sessions skipped"
        );
    }
    Ok(found)
}

fn fused_scores<'a>(
    conn: &Connection,
    message_sessions: &MessageSessions,
    not_operands: &[String],
    candidates: &mut HashMap<Rc<str>, DecodedSession>,
    ranks: &'a mut [(Rc<str>, f64)],
    vectors: &'a [VecHit],
) -> Result<(FusedScores<'a>, bool)> {
    let (mut merged, mut wanted) = rrf_merge_sessions(ranks, vectors);
    if !wanted.is_empty() && !not_operands.is_empty() {
        let excluded = message_sessions.matches(conn, &not_operands.join(" OR "));
        let failed = excluded.first_error.is_some();
        for id in wanted.extract_if(.., |id| failed || excluded.sessions.contains_key(*id)) {
            merged.remove(id);
        }
        if let Some(error) = excluded.first_error {
            warn!(%error, "NOT filter on vector results failed, using text search only");
            return Ok((merged, true));
        }
    }
    if wanted.is_empty() {
        return Ok((merged, false));
    }
    let mut stmt = conn.prepare(
        "SELECT session_id, source, file_path, project, slug, timestamp
         FROM sessions WHERE session_id IN (SELECT value FROM json_each(?1))",
    )?;
    let rows = stmt.query_map([json_ids(wanted.into_iter())], |row| {
        let id: Rc<str> = row.get(0)?;
        let decoded = decode_session_at(row, 0, id.to_string())?;
        Ok((id, decoded))
    })?;

    let mut unknown_source = 0;
    let mut db_errors = 0;
    for row in rows {
        match row {
            Ok((id, decoded)) => {
                unknown_source +=
                    usize::from(matches!(decoded, DecodedSession::UnknownSource { .. }));
                candidates.insert(id, decoded);
            }
            Err(error) => {
                if db_errors == 0 {
                    warn!(%error, "metadata query error");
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
    Ok((merged, false))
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

type VecHit = (Rc<str>, i64, f64);

fn query_vectors(
    conn: &Connection,
    embedder: &dyn Embed,
    text: &str,
    opts: &SearchOptions,
    now_ms: i64,
) -> Result<Option<Vec<VecHit>>> {
    let storage = read_scalar::<bool>(conn, "SELECT EXISTS (SELECT 1 FROM vec_chunks)", [])
        .context("Failed to probe vec_chunks for embeddings")
        .and_then(|present| present.then(|| vector_storage(conn)).transpose())
        .inspect_err(|e| warn!(error = %e, "vec_chunks probe failed, using text search only"))?;
    storage.and_then(|storage| -> Option<Result<_>> {
        let embedding = match model::timed("query embedding", || embedder.embed_query(text)) {
            Ok(embedding) => embedding,
            Err(EmbedError::NoTokens) => return None,
            Err(error) => return Some(Err(error.into())),
        };
        let (embedding_bytes, query_vector) = storage.bind_vector(&embedding);

        let sql = format!(
            "SELECT session_id, id, d FROM (SELECT c.session_id, c.id, v.distance AS d, row_number() OVER ( \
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
        let (mut sql, params) = opts.filtered_query(
            sql,
            "c.session_id",
            vec![embedding_bytes.into(), (VEC_CANDIDATE_COUNT as i64).into()],
            now_ms,
            Scope::Results,
        );
        sql.push_str(") WHERE n = 1 ORDER BY d, session_id");

        Some(read_rows(conn, &sql, rusqlite::params_from_iter(params), |row| {
            row.try_into()
        })
        .map_err(Into::into))
    }).transpose()
        .inspect_err(|e| warn!(error = %e, "vector search failed, using text search only"))
}

pub fn count_excluded_automated(
    conn: &Connection,
    query: Option<&str>,
    opts: &SearchOptions,
) -> Result<usize> {
    if opts.include_automated {
        return Ok(0);
    }
    let conn = &conn.unchecked_transaction()?;
    let now_ms = resolve_now_ms(opts)?;
    let hit_ids = match query {
        Some(query) => {
            let Some(fts_query) = keyword_query(conn, query)?.and_then(|k| k.match_query) else {
                return Ok(0);
            };
            let matched = MessageSessions::load(conn)?.matches(conn, &fts_query);
            if let Some(e) = matched.first_error {
                return Err(e.into());
            }
            Some(matched.session_ids_json())
        }
        None if opts.file.is_some() => None,
        None => return Ok(0),
    };
    let (sql, params) = opts.sessions_query(hit_ids, now_ms, Scope::ExcludedAutomated);
    let count: i64 = read_scalar(conn, &sql, rusqlite::params_from_iter(params))?;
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
    search_awaiting_embedder(conn, query.into(), opts, || embedder)
}

pub fn search_awaiting_embedder<'e>(
    conn: &Connection,
    query: Option<&str>,
    opts: &SearchOptions,
    await_embedder: impl FnOnce() -> Option<&'e dyn Embed>,
) -> Result<SearchOutcome> {
    if opts.limit == 0 {
        return Ok(SearchOutcome::default());
    }
    let conn = &conn.unchecked_transaction()?;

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
        return Ok(SearchOutcome::default());
    };
    let fts_query = keyword.match_query.as_deref();
    let (message_sessions, mut found) = model::timed("keyword search", || -> Result<_> {
        let message_sessions = MessageSessions::load(conn)?;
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
    let (scores, vec_degraded) = if let Ok(Some(hits)) = &vectors {
        let (scores, degraded) = fused_scores(
            conn,
            &message_sessions,
            &keyword.not_operands,
            &mut found.candidates,
            &mut found.ranks,
            hits,
        )?;
        let fused = scores
            .into_iter()
            .map(|(id, (score, chunk))| (id, score, score, chunk));
        (Either::Left(fused), degraded)
    } else {
        let keyword = found
            .ranks
            .iter()
            .map(|(id, rank)| (id.as_ref(), -rank, 0.0, None));
        (Either::Right(keyword), vectors.is_err())
    };
    let (sessions, metadata_incomplete) =
        ranked_sessions(scores, &mut found.candidates, opts.limit, now_ms);
    Ok(SearchOutcome {
        results: excerpt::fetch_chunks(conn, fts_query, &found.hits, sessions)?,
        vec_degraded,
        results_incomplete: metadata_incomplete
            || found.hits.errors > 0
            || found.hits.not_text_ids > 0,
    })
}

fn ranked_sessions<'a>(
    scores: impl Iterator<Item = (&'a str, f64, f64, Option<i64>)>,
    candidates: &mut HashMap<Rc<str>, DecodedSession>,
    limit: usize,
    now_ms: i64,
) -> (
    impl ExactSizeIterator<Item = (SessionData, Option<i64>)>,
    bool,
) {
    let mut best_skipped: Option<f64> = None;
    let readable = scores.filter_map(|(id, score, tie_break, chunk)| {
        let bound = match candidates.remove(id) {
            Some(DecodedSession::Known(session)) => {
                let adjusted = score * hybrid::recency_factor(now_ms, session.timestamp);
                return Some(((session, chunk), adjusted, tie_break));
            }
            Some(DecodedSession::UnknownSource { timestamp }) => {
                score * hybrid::recency_factor(now_ms, timestamp)
            }
            None => score.max(score * MAX_RECENCY_FACTOR),
        };
        best_skipped = Some(best_skipped.map_or(bound, |best| best.max(bound)));
        None
    });
    let top = readable.k_smallest_by(limit, |(left, a, raw_a), (right, b, raw_b)| {
        b.total_cmp(a)
            .then_with(|| raw_b.total_cmp(raw_a))
            .then_with(|| left.0.session_id.cmp(&right.0.session_id))
    });
    let results_incomplete = best_skipped.is_some_and(|best| {
        top.as_slice()
            .get(limit - 1)
            .is_none_or(|(_, cut, _)| best >= *cut)
    });
    (top.map(|(session, _, _)| session), results_incomplete)
}

fn file_list_outcome(
    conn: &Connection,
    opts: &SearchOptions,
    now_ms: i64,
) -> Result<SearchOutcome> {
    let (mut sql, params) = opts.sessions_query(None, now_ms, Scope::Results);
    sql.push_str(" ORDER BY s.timestamp DESC, s.session_id");

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(params), |row| {
        decode_session_at(row, 0, row.get(0)?)
    })?;

    let mut skipped = 0;
    let mut first_error = None;
    let results = rows
        .filter_map(|row| {
            match row {
                Ok(DecodedSession::Known(session)) => {
                    return Some(SearchResult {
                        session,
                        excerpt: String::new(),
                        chunk_id: None,
                    });
                }
                Ok(DecodedSession::UnknownSource { .. }) => {}
                Err(e) => {
                    first_error.get_or_insert(e);
                }
            }
            skipped += 1;
            None
        })
        .take(opts.limit)
        .collect();
    if skipped > 0 {
        let err_msg = first_error.map_or_else(|| "unknown source".to_owned(), |e| e.to_string());
        warn!(skipped, err_msg, "rows dropped in --file list");
    }
    Ok(SearchOutcome {
        results,
        vec_degraded: false,
        results_incomplete: skipped > 0,
    })
}

#[cfg(test)]
mod tests;
