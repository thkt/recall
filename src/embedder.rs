use std::collections::{HashMap, HashSet};

use crate::batch::split_batch;
use crate::db::{
    RECORD_VECTOR_RANGE, collect_present, delete_chunk_vectors, is_contiguous_range, read_column,
};
use crate::embedding::{ChunkedEmbedding, Embed};
use anyhow::{Result, ensure};
use itertools::Itertools;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior};

use crate::index_observer::Observer;

pub(crate) use crate::embedding::EmbedOptions;

#[derive(Default, serde::Serialize)]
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

pub(crate) const INT8_SCALE: f32 = 300.0;

#[allow(clippy::cast_possible_truncation)]
pub(crate) fn quantize_int8(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values
        .into_iter()
        .map(|value| {
            let level = (value * INT8_SCALE).round().clamp(-127.0, 127.0) as i8;
            level.cast_unsigned()
        })
        .collect()
}

struct BatchEmbedder<'a> {
    conn: &'a mut Connection,
    embedder: &'a dyn Embed,
    options: &'a EmbedOptions,
    observer: &'a Observer,
    first_save_error: Option<anyhow::Error>,
}

enum Inference {
    Succeeded,
    Failed,
}

impl BatchEmbedder<'_> {
    fn infer_and_save(&mut self, batch: &[PendingChunk], first_attempt: bool) -> Inference {
        let texts = batch
            .iter()
            .map(|c| c.content.as_str())
            .unique()
            .collect_vec();
        self.observer.add_count("inference_batches", 1);
        self.observer.add_count("inference_chunks", batch.len());
        let inference = self.observer.stage("inference");
        let vectors = self
            .embedder
            .embed_documents_batch(&texts, self.options)
            .ok()
            .filter(|vectors| vectors.len() == texts.len());
        inference.finish(if vectors.is_some() {
            "complete; not saved"
        } else {
            "failed; not saved"
        });
        if first_attempt {
            self.observer
                .update_count("chunks_unattempted", |n| n - batch.len());
        }
        let Some(vectors) = vectors else {
            return Inference::Failed;
        };
        let by_text: HashMap<_, _> = texts.into_iter().zip(vectors).collect();
        let embeddings = batch.iter().map(|chunk| &by_text[chunk.content.as_str()]);
        let save = self.observer.stage("embedding_db_save");
        match save_embeddings(self.conn, batch, embeddings) {
            Ok(saved) => {
                self.observer.add_count("chunks_stale", batch.len() - saved);
                self.observer.add_count("chunks_saved", saved);
                save.finish(if saved == 0 {
                    "no current results to save"
                } else {
                    "committed"
                });
            }
            Err(error) => {
                self.observer.add_count("chunks_save_failed", batch.len());
                self.first_save_error.get_or_insert(error);
                save.finish("failed; batch rolled back");
            }
        }
        Inference::Succeeded
    }

    fn process(&mut self, mut failed: &[PendingChunk]) {
        use Inference::{Failed, Succeeded};

        if let Succeeded = self.infer_and_save(failed, true) {
            return;
        }
        while failed.len() > 1 {
            let (left, right) = failed.split_at(failed.len() / 2);
            let inferred = [left, right].map(|half| self.infer_and_save(half, false));
            failed = match inferred {
                [Succeeded, Succeeded] => return,
                [Succeeded, Failed] => right,
                [Failed, Succeeded] => left,
                [Failed, Failed] => break,
            };
        }
        self.observer.add_count("chunks_failed", failed.len());
    }
}

fn save_embeddings<'a>(
    conn: &mut Connection,
    batch: &[PendingChunk],
    embeddings: impl IntoIterator<Item = &'a ChunkedEmbedding>,
) -> Result<usize> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let current: Vec<_> = {
        let mut check = tx.prepare_cached(
            "SELECT vec_rowid_lo, vec_rowid_hi FROM qa_chunks \
                 WHERE id = ?1 AND content = ?2 AND generation = ?3",
        )?;
        collect_present(embeddings.into_iter().zip(batch).map(|(embedding, chunk)| {
            let id = chunk.identity.id;
            check
                .query_row((id, &chunk.content, chunk.identity.generation), |row| {
                    Ok((embedding, id, row.try_into()?))
                })
                .optional()
        }))?
    };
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
    let mut record = tx.prepare_cached(RECORD_VECTOR_RANGE)?;
    for (chunked, id, _) in &current {
        let windows = chunked.chunks();
        let mut write = |sub_idx: usize, vector: &[f32]| {
            insert.execute((quantize_int8(vector.iter().copied()), id, sub_idx as i64))
        };
        write(0, &windows[0])?;
        let lo = tx.last_insert_rowid();
        for (sub_idx, vector) in windows.iter().enumerate().skip(1) {
            write(sub_idx, vector)?;
        }
        let hi = tx.last_insert_rowid();
        ensure!(
            is_contiguous_range(lo, hi, windows.len()),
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
    scan_pending(
        &tx,
        "SELECT id, generation, length(CAST(content AS BLOB)) FROM qa_chunks",
        |id, row| {
            pending.push(PendingIdentity {
                id,
                generation: row.get(1)?,
                bytes: i64::from(row.get::<_, u32>(2)?),
            });
            Ok(())
        },
    )?;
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
    collect_present(identities.iter().map(|identity| {
        query
            .query_row((identity.id, identity.generation), |row| {
                Ok(PendingChunk {
                    identity,
                    content: row.get(0)?,
                })
            })
            .optional()
    }))
}

pub(crate) fn embed_pending_observed(
    conn: &mut Connection,
    embedder: &dyn Embed,
    options: &EmbedOptions,
    observer: &Observer,
) -> Result<EmbedResult> {
    let extraction = observer.stage("pending_extraction");
    let pending = pending_snapshot(conn)?;
    extraction.finish("complete; identity snapshot");
    observer.start_embedding(pending.len());
    observer.set_counts([
        (
            "pending_metadata_bytes",
            pending.capacity() * size_of::<PendingIdentity>(),
        ),
        ("pending_body_bytes_peak", 0),
        ("pending_page_chunks_peak", 0),
        ("pending_pages", 0),
    ]);
    let mut run = BatchEmbedder {
        conn,
        embedder,
        options,
        observer,
        first_save_error: None,
    };
    let mut remaining = pending.as_slice();
    while !remaining.is_empty() {
        let extraction = observer.stage("pending_extraction");
        let (page, rest) = split_batch(remaining, PENDING_PAGE_CHUNKS, |chunk| chunk.bytes);
        remaining = rest;
        let chunks = load_page(run.conn, page)?;
        let disappeared = page.len() - chunks.len();
        observer.add_count("chunks_stale", disappeared);
        observer.set_counts([("chunks_unattempted", remaining.len() + chunks.len())]);
        let bytes = chunks.iter().map(|chunk| chunk.content.len()).sum();
        observer.update_count("pending_body_bytes_peak", |peak| peak.max(bytes));
        observer.update_count("pending_page_chunks_peak", |peak| peak.max(chunks.len()));
        observer.add_count("pending_pages", 1);
        extraction.finish("page loaded");
        for batch in chunks.chunks(EMBED_BATCH_SIZE) {
            run.process(batch);
            observer.embedding_progress();
        }
        if chunks.is_empty() {
            observer.embedding_progress();
        }
    }
    match run.first_save_error {
        Some(error) => Err(error),
        None => Ok(EmbedResult {
            embedded: observer.recorded_count("chunks_saved"),
            failed_count: observer.recorded_count("chunks_failed"),
        }),
    }
}

pub(crate) fn pending_count(conn: &Connection) -> Result<usize> {
    scan_pending(conn, "SELECT id FROM qa_chunks", |_, _| Ok(()))
}

fn scan_pending(
    conn: &Connection,
    sql: &str,
    mut visit: impl FnMut(i64, &rusqlite::Row) -> rusqlite::Result<()>,
) -> Result<usize> {
    let embedded: HashSet<i64> = read_column(conn, "SELECT chunk_id FROM vec_chunks", [])?;
    let mut stmt = conn.prepare(sql)?;
    let mut rows = stmt.query([])?;
    let mut count = 0;
    while let Some(row) = rows.next()? {
        let id = row.get(0)?;
        if !embedded.contains(&id) {
            visit(id, row)?;
            count += 1;
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::{MockEmbedder, assert_resume, embed_pending};
