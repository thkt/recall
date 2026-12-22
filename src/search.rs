use std::collections::HashMap;
use std::ops::Deref;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::embedding::{Embed, EmbedError};
use crate::fts_query::KeywordQuery;
pub(crate) use crate::fts_query::Query;
use anyhow::{Context, Result};
use clap::builder::TypedValueParser as _;
use itertools::{Either, Itertools};
use rusqlite::Connection;
use tracing::warn;

use crate::db::{embedded_chunks, json_ids, read_rows, read_scalar, table_def};
use crate::embedder::quantize_int8;
use crate::error::RecallError;
use crate::model;
use crate::parser::{SessionData, Source};

pub(crate) mod filter;

mod excerpt;
mod hybrid;
mod message_sessions;
mod short_terms;

use filter::SessionQuery;
use hybrid::{Candidate, rrf_merge_sessions};
use message_sessions::TextHits;

pub(crate) const MAX_LIMIT: u16 = 100;
const VEC_CANDIDATE_COUNT: usize = 3 * MAX_LIMIT as usize;
const SQLITE_VEC_VEC0_K_MAX: usize = 4096;
const _: () = assert!(VEC_CANDIDATE_COUNT <= SQLITE_VEC_VEC0_K_MAX);

#[cfg_attr(test, derive(Debug, PartialEq))]
pub struct SearchResult {
    pub session: SessionData,
    pub excerpt: String,
    pub chunk_id: Option<i64>,
    pub turn: Option<(i64, String)>,
}

#[cfg_attr(test, derive(Debug, PartialEq))]
#[derive(Default)]
pub struct SearchOutcome {
    pub results: Vec<SearchResult>,
    pub excluded_automated: usize,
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
    #[arg(
        long,
        help = "Search replies to a question containing this literal text (text search only)"
    )]
    pub question: Option<String>,

    #[arg(
        long,
        help = "If no full text match remains, allow one missing word in a plain query (3–16 distinct words, at least two with 3+ characters)"
    )]
    pub partial: bool,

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

struct KeywordSessions<'a> {
    hits: &'a TextHits,
    excluded_automated: usize,
    ranks: Vec<(&'a str, f64)>,
    candidates: HashMap<&'a str, Candidate>,
}

fn earlier_keyword_hit<K: Ord>(rank: f64, key: &K, prior_rank: f64, prior_key: &K) -> bool {
    rank.total_cmp(&prior_rank)
        .then_with(|| key.cmp(prior_key))
        .is_lt()
}

fn find_keyword_sessions<'a>(
    conn: &Connection,
    opts: &SearchOptions,
    hits: &'a mut TextHits,
    now_ms: i64,
) -> Result<KeywordSessions<'a>> {
    let mut ranks = Vec::new();
    let mut candidates = HashMap::<&str, Candidate>::new();
    let query = opts.sessions_query(Some(hits.session_ids_json()), now_ms);
    let mut stmt = conn
        .prepare(&query.sql)
        .context("Failed to prepare search query")?;
    let rows = stmt
        .query_map(rusqlite::params_from_iter(&query.params), |row| {
            let id: String = row.get(0)?;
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
                hits.errors += 1;
                hits.first_error.get_or_insert(e);
                continue;
            }
        };
        let (id, hit) = hits.sessions.get_key_value(&id).expect("id from text hits");
        let (id, rank) = (id.as_str(), hit.rank);
        ranks.push((id, rank));
        let candidate = candidates.entry(id).or_default();
        match metadata {
            Some(Ok(decoded)) => {
                unknown_source +=
                    usize::from(matches!(decoded, DecodedSession::UnknownSource { .. }));
                candidate.session = Some(decoded);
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
                    first_metadata_error = Some((rank, id, error));
                }
            }
            None => missing_row += 1,
        }
        candidate.session = None;
    }
    if let Some(err) = &hits.first_error {
        if ranks.is_empty() {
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
    Ok(KeywordSessions {
        hits,
        ranks,
        candidates,
        excluded_automated: query.excluded_automated(conn)?,
    })
}

fn load_vector_only_sessions(
    conn: &Connection,
    candidates: &mut HashMap<&str, Candidate>,
    wanted: Vec<&str>,
) -> Result<()> {
    if wanted.is_empty() {
        return Ok(());
    }
    let mut stmt = conn.prepare(
        "SELECT session_id, source, file_path, project, slug, timestamp
         FROM sessions WHERE session_id IN (SELECT value FROM json_each(?1))",
    )?;
    let rows = stmt.query_map([json_ids(wanted.into_iter())], |row| {
        let id: String = row.get(0)?;
        let decoded = decode_session_at(row, 0, id.clone())?;
        Ok((id, decoded))
    })?;

    let mut unknown_source = 0;
    let mut db_errors = 0;
    for row in rows {
        match row {
            Ok((id, decoded)) => {
                unknown_source +=
                    usize::from(matches!(decoded, DecodedSession::UnknownSource { .. }));
                if let Some(candidate) = candidates.get_mut(id.as_str()) {
                    candidate.session = Some(decoded);
                }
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

type VecHit = (String, i64, f64);

fn has_vectors(conn: &Connection) -> Result<bool> {
    read_scalar(
        conn,
        concat!(
            "SELECT EXISTS (SELECT 1 FROM vec_chunks WHERE EXISTS (",
            embedded_chunks!(),
            " AND id = vec_chunks.rowid))"
        ),
        [],
    )
    .context("Failed to probe vec_chunks for embeddings")
    .inspect_err(|e| warn!(error = %e, "vec_chunks probe failed, using text search only"))
}

fn nearest_chunks_query(opts: &SearchOptions, embedding: Vec<f32>, now_ms: i64) -> SessionQuery {
    let mut query = opts.filtered_query(
        concat!(
            "SELECT c.session_id, c.id, v.distance FROM qa_chunks c
             JOIN (SELECT rowid, distance FROM vec_chunks
                   WHERE embedding MATCH vec_int8(?) AND rowid IN (",
            embedded_chunks!()
        )
        .to_owned(),
        "qa_chunks.session_id",
        vec![quantize_int8(embedding).into()],
        now_ms,
        None,
    );
    query.sql.push_str(
        ") ORDER BY distance LIMIT ?) v ON c.id = v.rowid
         ORDER BY v.distance, c.session_id, c.id",
    );
    query
}

fn query_vectors(
    conn: &Connection,
    embedder: &dyn Embed,
    text: &str,
    opts: &SearchOptions,
    now_ms: i64,
) -> Result<Option<Vec<VecHit>>> {
    let warn_failure = |error: &anyhow::Error| {
        warn!(error = %error, "vector search failed, using text search only");
    };
    let embedding = match model::timed("query embedding", || embedder.embed_query(text)) {
        Ok(embedding) => embedding,
        Err(EmbedError::NoTokens) => return Ok(None),
        Err(error) => return Err(error.into()).inspect_err(warn_failure),
    };
    let query = nearest_chunks_query(opts, embedding, now_ms);
    let nearest = |k: usize| -> Result<(Vec<VecHit>, bool)> {
        let limit = (k as i64).into();
        let chunks: Vec<VecHit> = read_rows(
            conn,
            &query.sql,
            rusqlite::params_from_iter(query.params.iter().chain([&limit])),
            |row| row.try_into(),
        )?;
        let full = chunks.len() == k;
        let sessions = chunks
            .into_iter()
            .unique_by(|hit| hit.0.clone())
            .take(VEC_CANDIDATE_COUNT)
            .collect();
        Ok((sessions, full))
    };
    let (hits, full) = nearest(VEC_CANDIDATE_COUNT).inspect_err(warn_failure)?;
    if full && hits.len() < usize::from(MAX_LIMIT) {
        let (more, _) = nearest(SQLITE_VEC_VEC0_K_MAX).inspect_err(warn_failure)?;
        return Ok(Some(more));
    }
    Ok(Some(hits))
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
    search_with_loader(conn, &Query::parse(query.into())?, opts, || || embedder)
}

pub fn search_with_loader<'e, E: Deref<Target = dyn Embed + 'e>, F: FnOnce() -> Option<E>>(
    conn: &Connection,
    query: &Query,
    opts: &SearchOptions,
    start_loading: impl FnOnce() -> F,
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

    let (keyword, semantic) = match query {
        Query::Files => return file_list_outcome(conn, opts, now_ms),
        Query::Empty => return Ok(SearchOutcome::default()),
        Query::Turn(terms) => (terms, &None),
        Query::Text { keyword, semantic } => (keyword, semantic),
    };
    let loading = match semantic.filter(|_| opts.question.is_none()) {
        Some(text) => has_vectors(conn).map(|present| present.then(|| (text, start_loading()))),
        None => Ok(None),
    };
    let mut text = TextHits::default();
    let mut found = model::timed("keyword search", || {
        if matches!(query, Query::Turn(_)) {
            text.collect_turns(conn, keyword)?;
        } else {
            text.collect_matches(conn, keyword, opts.question.as_deref());
        }
        find_keyword_sessions(conn, opts, &mut text, now_ms)
    })?;
    let partial;
    let mut relaxed;
    let keyword = if opts.partial
        && found.ranks.is_empty()
        && found.hits.not_text_ids == 0
        && opts.question.is_none()
        && let Some(queries) = semantic.and_then(Query::partial)
    {
        partial = queries;
        relaxed = TextHits::default();
        relaxed.collect_matches(conn, &partial, None);
        found = find_keyword_sessions(conn, opts, &mut relaxed, now_ms)?;
        &partial
    } else {
        keyword
    };
    let vectors = loading.and_then(|pending| {
        let Some((text, finish)) = pending else {
            return Ok(None);
        };
        let Some(model) = finish() else {
            return Ok(None);
        };
        query_vectors(conn, &*model, text, opts, now_ms)
    });
    let scores = if let Ok(Some(hits)) = &vectors {
        let multi_word = semantic.is_some_and(|q| q.split_whitespace().nth(1).is_some());
        let wanted = rrf_merge_sessions(&mut found.candidates, &mut found.ranks, hits, multi_word);
        load_vector_only_sessions(conn, &mut found.candidates, wanted)?;
        Either::Left(
            found
                .candidates
                .into_values()
                .map(|c| (c.session, c.score, c.score, c.chunk)),
        )
    } else {
        Either::Right(found.ranks.into_iter().map(move |(id, rank)| {
            let session = found.candidates.remove(id).and_then(|c| c.session);
            (session, -rank, 0.0, None)
        }))
    };
    let (sessions, metadata_incomplete) = hybrid::ranked_sessions(scores, opts.limit, now_ms);
    Ok(SearchOutcome {
        excluded_automated: found.excluded_automated,
        results: excerpt::search_results(conn, keyword, found.hits, sessions)?,
        vec_degraded: vectors.is_err(),
        results_incomplete: metadata_incomplete
            || found.hits.errors > 0
            || found.hits.not_text_ids > 0,
    })
}

fn file_list_outcome(
    conn: &Connection,
    opts: &SearchOptions,
    now_ms: i64,
) -> Result<SearchOutcome> {
    let mut query = opts.sessions_query(None, now_ms);
    query
        .sql
        .push_str(" ORDER BY s.timestamp DESC, s.session_id");

    let mut stmt = conn.prepare(&query.sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(&query.params), |row| {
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
                        turn: None,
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
        excluded_automated: query.excluded_automated(conn)?,
        vec_degraded: false,
        results_incomplete: skipped > 0,
    })
}

#[cfg(test)]
mod tests;
