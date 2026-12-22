use std::collections::HashSet;
use std::iter;

use anyhow::{Result, ensure};
use rusqlite::{Connection, params_from_iter, types::Value};
use tracing::debug;

use super::{SearchOptions, VecHit, filter::SessionQuery};
use crate::db::{embedded_chunks, read_rows, table_def, vec_chunks_def};
use crate::embedder::quantize_int8;
use crate::embedding::EMBEDDING_DIMS;

pub(super) struct NearestChunks<'a> {
    conn: &'a Connection,
    embedding: Vec<u8>,
    searchable: SessionQuery,
    scanned: Option<Vec<ScannedChunk>>,
}

struct ScannedChunk {
    squared_distance: i32,
    id: i64,
}

impl<'a> NearestChunks<'a> {
    pub(super) fn new(
        conn: &'a Connection,
        opts: &SearchOptions,
        embedding: Vec<f32>,
        now_ms: i64,
    ) -> Self {
        let embedding = quantize_int8(embedding);
        let searchable = searchable_chunks(opts, now_ms);
        let scanned = scan_vectors(conn, &embedding, &searchable)
            .inspect_err(|error| debug!(%error, "vector scan failed, using the vec0 query"))
            .ok();
        Self {
            conn,
            embedding,
            searchable,
            scanned,
        }
    }

    pub(super) fn first(&self, k: usize) -> Result<Vec<VecHit>> {
        let Some(scanned) = &self.scanned else {
            return self.query_vec0(k);
        };
        let mut session = self
            .conn
            .prepare("SELECT session_id FROM qa_chunks WHERE id = ?1")?;
        let mut hits: Vec<VecHit> = scanned
            .iter()
            .take(k)
            .map(|chunk| {
                let session_id = session.query_row([chunk.id], |row| row.get(0))?;
                let distance = f64::from(chunk.squared_distance).sqrt();
                Ok((session_id, chunk.id, distance))
            })
            .collect::<Result<_>>()?;
        hits.sort_by(|a, b| {
            a.2.total_cmp(&b.2)
                .then_with(|| (&a.0, a.1).cmp(&(&b.0, b.1)))
        });
        Ok(hits)
    }

    fn query_vec0(&self, k: usize) -> Result<Vec<VecHit>> {
        let sql = format!(
            "SELECT c.session_id, c.id, v.distance FROM qa_chunks c
             JOIN (SELECT rowid, distance FROM vec_chunks
                   WHERE embedding MATCH vec_int8(?) AND rowid IN ({})
                   ORDER BY distance LIMIT ?) v ON c.id = v.rowid
             ORDER BY v.distance, c.session_id, c.id",
            self.searchable.sql
        );
        let embedding = Value::from(self.embedding.clone());
        let limit = Value::from(i64::try_from(k)?);
        let params = iter::once(&embedding)
            .chain(&self.searchable.params)
            .chain([&limit]);
        Ok(read_rows(
            self.conn,
            &sql,
            params_from_iter(params),
            |row| row.try_into(),
        )?)
    }
}

pub(super) fn searchable_chunks(opts: &SearchOptions, now_ms: i64) -> SessionQuery {
    opts.filtered_query(
        embedded_chunks!().to_owned(),
        "qa_chunks.session_id",
        Vec::new(),
        now_ms,
        None,
    )
}

fn scan_vectors(
    conn: &Connection,
    embedding: &[u8],
    searchable: &SessionQuery,
) -> Result<Vec<ScannedChunk>> {
    let layout = table_def(conn, "vec_chunks")?;
    ensure!(
        layout.is_some_and(|sql| sql.ends_with(&vec_chunks_def())),
        "vec_chunks has another layout"
    );
    let embedding = embedding.try_into()?;
    let searchable: HashSet<i64> = read_rows(
        conn,
        &searchable.sql,
        params_from_iter(&searchable.params),
        |row| row.get(0),
    )?;
    let mut scanned = Vec::with_capacity(searchable.len());
    let mut blocks = conn.prepare(
        "SELECT validity, rowids, vectors FROM vec_chunks_chunks
         LEFT JOIN vec_chunks_vector_chunks00 v ON v._rowid_ = chunk_id
         ORDER BY chunk_id",
    )?;
    let mut blocks = blocks.query([])?;
    while let Some(block) = blocks.next()? {
        let validity = block.get_ref(0)?.as_blob()?;
        let (ids, _) = block.get_ref(1)?.as_blob()?.as_chunks();
        let (vectors, _) = block.get_ref(2)?.as_blob()?.as_chunks();
        ensure!(
            ids.len() == vectors.len() && ids.len() == validity.len() * 8,
            "vector block sizes do not match"
        );
        // why-not: slots are read backwards because vec0 prefers the later slot of a block on a tie
        for (slot, (&id, vector)) in iter::zip(ids, vectors).enumerate().rev() {
            let id = i64::from_ne_bytes(id);
            if validity[slot / 8] >> (slot % 8) & 1 == 1 && searchable.contains(&id) {
                scanned.push(ScannedChunk {
                    squared_distance: squared_distance(embedding, vector),
                    id,
                });
            }
        }
    }
    scanned.sort_by_key(|chunk| chunk.squared_distance);
    Ok(scanned)
}

fn squared_distance(a: &[u8; EMBEDDING_DIMS], b: &[u8; EMBEDDING_DIMS]) -> i32 {
    iter::zip(a, b)
        .map(|(a, b)| {
            let difference = i32::from(a.cast_signed()) - i32::from(b.cast_signed());
            difference * difference
        })
        .sum()
}

#[cfg(test)]
mod tests;
