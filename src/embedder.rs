use std::collections::{HashMap, HashSet};
use std::result::Result as StdResult;

use crate::batch::split_batch;
use crate::db::{delete_chunk_vectors, is_contiguous_range};
use crate::embedding::{ChunkedEmbedding, Embed, EmbedError};
use anyhow::{Result, ensure};
use rusqlite::{Connection, OptionalExtension, Result as SqlResult, Row, TransactionBehavior};

use crate::index_observer::Observer;

pub(crate) use crate::embedding::EmbedOptions;

#[derive(Default)]
pub(crate) struct EmbedResult {
    pub embedded: usize,
    pub failed_count: usize,
}

const EMBED_BATCH_SIZE: usize = 128;
const PENDING_PAGE_CHUNKS: usize = 1024;

struct PendingIdentity {
    id: i64,
    generation: i64,
    bytes: i64,
}

struct PendingChunk<'a> {
    identity: &'a PendingIdentity,
    content: String,
}

pub(crate) fn f32_as_bytes(v: &[f32]) -> &[u8] {
    bytemuck::cast_slice(v)
}

pub(crate) const INT8_SCALE: f32 = 300.0;

#[allow(clippy::cast_possible_truncation)]
pub(crate) fn int8_level(value: f32) -> u8 {
    let level = (value * INT8_SCALE).round().clamp(-127.0, 127.0) as i8;
    level.cast_unsigned()
}

pub(crate) fn quantize_int8(values: &[f32]) -> Vec<u8> {
    values.iter().copied().map(int8_level).collect()
}

struct BatchEmbedder<'a> {
    conn: &'a mut Connection,
    embedder: &'a dyn Embed,
    on_progress: Option<&'a dyn Fn(usize, usize)>,
    options: &'a EmbedOptions,
    observer: &'a Observer,
    total: usize,
    result: EmbedResult,
    first_save_error: Option<anyhow::Error>,
}

impl BatchEmbedder<'_> {
    fn infer(&mut self, batch: &[PendingChunk]) -> StdResult<Vec<ChunkedEmbedding>, EmbedError> {
        let mut positions = HashMap::with_capacity(batch.len());
        let mut texts = Vec::with_capacity(batch.len());
        let mut owners = Vec::with_capacity(batch.len());
        for chunk in batch {
            let text = chunk.content.as_str();
            owners.push(*positions.entry(text).or_insert_with(|| {
                texts.push(text);
                texts.len() - 1
            }));
        }
        self.observer.update_count("inference_batches", |n| n + 1);
        self.observer
            .update_count("inference_chunks", |n| n + batch.len());
        let inference = self.observer.stage("inference");
        let result = self
            .embedder
            .embed_documents_batch(&texts, self.options)
            .and_then(|vectors| {
                if vectors.len() != texts.len() {
                    return Err(anyhow::anyhow!(
                        "embedding batch returned the wrong number of documents"
                    )
                    .into());
                }
                if vectors.len() == batch.len() {
                    return Ok(vectors);
                }
                Ok(owners
                    .into_iter()
                    .map(|index| vectors[index].clone())
                    .collect())
            });
        inference.finish(if result.is_ok() {
            "complete; not saved"
        } else {
            "failed; not saved"
        });
        result
    }

    fn retry_halves(&mut self, mut failed: &[PendingChunk]) {
        while failed.len() > 1 {
            let (left, right) = failed.split_at(failed.len() / 2);
            let inferred = [left, right].map(|half| {
                self.infer(half)
                    .map(|embeddings| self.save(half, &embeddings))
                    .is_ok()
            });
            failed = match inferred {
                [true, true] => return,
                [true, false] => right,
                [false, true] => left,
                [false, false] => break,
            };
        }
        self.result.failed_count += failed.len();
        self.observer
            .count("chunks_failed", self.result.failed_count);
    }

    fn save(&mut self, batch: &[PendingChunk], embeddings: &[ChunkedEmbedding]) {
        let observer = self.observer;
        let save = observer.stage("embedding_db_save");
        let saved = match save_embeddings(self.conn, batch, embeddings) {
            Ok(saved) => saved,
            Err(error) => {
                observer.update_count("chunks_save_failed", |n| n + batch.len());
                self.first_save_error.get_or_insert(error);
                save.finish("failed; batch rolled back");
                return;
            }
        };
        observer.update_count("chunks_stale", |n| n + (batch.len() - saved));
        self.result.embedded += saved;
        observer.count("chunks_saved", self.result.embedded);
        save.finish(if saved == 0 {
            "no current results to save"
        } else {
            "committed"
        });
        if saved > 0
            && let Some(cb) = &self.on_progress
        {
            cb(self.result.embedded, self.total);
        }
    }
}

fn save_embeddings(
    conn: &mut Connection,
    batch: &[PendingChunk],
    embeddings: &[ChunkedEmbedding],
) -> Result<usize> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let mut current = Vec::new();
    {
        let mut check = tx.prepare_cached(
            "SELECT vec_rowid_lo, vec_rowid_hi FROM qa_chunks \
                 WHERE id = ?1 AND content = ?2 AND generation = ?3",
        )?;
        for (chunked, chunk) in embeddings.iter().zip(batch) {
            if let Some(recorded) = check
                .query_row(
                    rusqlite::params![chunk.identity.id, chunk.content, chunk.identity.generation],
                    |row| Ok((row.get::<_, Option<i64>>(0)?, row.get::<_, Option<i64>>(1)?)),
                )
                .optional()?
            {
                current.push((chunked, chunk.identity.id, recorded));
            }
        }
    }
    if current.is_empty() {
        return Ok(0);
    }
    for (_, id, recorded) in &current {
        if let (Some(lo), Some(hi)) = *recorded {
            delete_chunk_vectors(&tx, *id, lo, hi)?;
        }
    }
    let mut insert = tx.prepare_cached(
        "INSERT INTO vec_chunks (embedding, chunk_id, sub_idx) VALUES (vec_int8(?1), ?2, ?3)",
    )?;
    let mut record = tx.prepare_cached(
        "UPDATE qa_chunks SET vec_rowid_lo = ?1, vec_rowid_hi = ?2 WHERE id = ?3",
    )?;
    for (chunked, id, _) in &current {
        let mut range: Option<(i64, i64)> = None;
        for (sub_idx, sub_emb) in chunked.chunks().iter().enumerate() {
            insert.execute(rusqlite::params![
                quantize_int8(sub_emb),
                id,
                sub_idx as i64
            ])?;
            let rowid = tx.last_insert_rowid();
            range = Some(range.map_or((rowid, rowid), |(lo, _)| (lo, rowid)));
        }
        let (lo, hi) = range.expect("a ChunkedEmbedding holds at least one embedding");
        ensure!(
            is_contiguous_range(lo, hi, chunked.chunks().len()),
            "embeddings of chunk {id} received rowids {lo}..={hi} that are not consecutive"
        );
        record.execute(rusqlite::params![lo, hi, id])?;
    }
    drop(insert);
    drop(record);
    tx.commit()?;
    Ok(current.len())
}

fn pending_snapshot(conn: &Connection) -> Result<Vec<PendingIdentity>> {
    let tx = conn.unchecked_transaction()?;
    let mut pending = Vec::new();
    visit_pending(&tx, true, |row| {
        pending.push(PendingIdentity {
            id: row.get(0)?,
            generation: row.get(1)?,
            bytes: i64::from(row.get::<_, u32>(2)?),
        });
        Ok(())
    })?;
    tx.commit()?;
    pending.sort_unstable_by_key(|chunk| (chunk.bytes, chunk.id));
    Ok(pending)
}

fn load_page<'a>(
    conn: &Connection,
    identities: &'a [PendingIdentity],
) -> Result<Vec<PendingChunk<'a>>> {
    let mut query =
        conn.prepare_cached("SELECT content FROM qa_chunks WHERE id = ?1 AND generation = ?2")?;
    let mut chunks = Vec::with_capacity(identities.len());
    for identity in identities {
        if let Some(content) = query
            .query_row(rusqlite::params![identity.id, identity.generation], |row| {
                row.get(0)
            })
            .optional()?
        {
            chunks.push(PendingChunk { identity, content });
        }
    }
    Ok(chunks)
}

pub(crate) fn embed_pending_observed(
    conn: &mut Connection,
    embedder: &dyn Embed,
    on_progress: Option<&dyn Fn(usize, usize)>,
    options: &EmbedOptions,
    observer: &Observer,
) -> Result<EmbedResult> {
    let extraction = observer.stage("pending_extraction");
    let pending = pending_snapshot(conn)?;
    extraction.finish("complete; identity snapshot");
    observer.start_embedding(pending.len());
    observer.count(
        "pending_metadata_bytes",
        pending.capacity() * size_of::<PendingIdentity>(),
    );
    observer.count("pending_body_bytes_peak", 0);
    observer.count("pending_page_chunks_peak", 0);
    observer.count("pending_pages", 0);
    let mut run = BatchEmbedder {
        conn,
        embedder,
        on_progress,
        options,
        observer,
        total: pending.len(),
        result: EmbedResult::default(),
        first_save_error: None,
    };
    let mut remaining = pending.as_slice();
    while !remaining.is_empty() {
        let extraction = observer.stage("pending_extraction");
        let (page, rest) = split_batch(remaining, PENDING_PAGE_CHUNKS, |chunk| chunk.bytes);
        remaining = rest;
        let chunks = load_page(run.conn, page)?;
        let disappeared = page.len() - chunks.len();
        observer.update_count("chunks_stale", |n| n + disappeared);
        observer.count("chunks_unattempted", remaining.len() + chunks.len());
        let bytes = chunks.iter().map(|chunk| chunk.content.len()).sum();
        observer.update_count("pending_body_bytes_peak", |peak| peak.max(bytes));
        observer.update_count("pending_page_chunks_peak", |peak| peak.max(chunks.len()));
        observer.update_count("pending_pages", |n| n + 1);
        extraction.finish("page loaded");
        for batch in chunks.chunks(EMBED_BATCH_SIZE) {
            let inferred = run.infer(batch);
            observer.update_count("chunks_unattempted", |n| n - batch.len());
            match inferred {
                Ok(embeddings) => run.save(batch, &embeddings),
                Err(_) => run.retry_halves(batch),
            }
            observer.embedding_progress();
        }
        if chunks.is_empty() {
            observer.embedding_progress();
        }
    }
    match run.first_save_error {
        Some(error) => Err(error),
        None => Ok(run.result),
    }
}

pub(crate) fn pending_count(conn: &Connection) -> Result<usize> {
    visit_pending(conn, false, |_| Ok(()))
}

fn visit_pending(
    conn: &Connection,
    with_lengths: bool,
    mut visit: impl FnMut(&Row<'_>) -> SqlResult<()>,
) -> Result<usize> {
    let embedded: HashSet<i64> = {
        let mut stmt = conn.prepare("SELECT chunk_id FROM vec_chunks")?;
        let rows = stmt.query_map([], |row| row.get::<_, i64>(0))?;
        rows.collect::<StdResult<_, _>>()?
    };
    let sql = if with_lengths {
        "SELECT id, generation, length(CAST(content AS BLOB)) FROM qa_chunks"
    } else {
        "SELECT id FROM qa_chunks"
    };
    let mut stmt = conn.prepare(sql)?;
    let mut rows = stmt.query([])?;
    let mut count = 0;
    while let Some(row) = rows.next()? {
        if !embedded.contains(&row.get::<_, i64>(0)?) {
            visit(row)?;
            count += 1;
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::{MockEmbedder, embed_pending};
