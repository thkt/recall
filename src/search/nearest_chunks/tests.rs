use std::collections::HashMap;

use super::*;
use crate::db::{open_db, setup_test_db};
use crate::embedder::INT8_SCALE;
use crate::search::CurrentSession;
use crate::test_support::TestSql as _;

const DISTINCT_VECTORS: i64 = 12;

fn vector(seed: i64) -> Vec<f32> {
    let mut state = seed + 1;
    iter::repeat_with(|| {
        state = state * 48_271 % 2_147_483_647;
        (state % 81 - 40) as f32 / INT8_SCALE
    })
    .take(EMBEDDING_DIMS)
    .collect()
}

fn store_chunks(conn: &Connection, ids: impl IntoIterator<Item = i64>) {
    let mut vectors = HashMap::new();
    let mut chunk = conn.prepare(
        "INSERT INTO qa_chunks (id, session_id, content, embedded) VALUES (?1, 's' || (?1 * 7 % 40), '', 1)",
    ).unwrap();
    let mut insert = conn
        .prepare("INSERT INTO vec_chunks (rowid, embedding) VALUES (?1, vec_int8(?2))")
        .unwrap();
    for id in ids {
        let seed = id * id % DISTINCT_VECTORS;
        let bytes = vectors
            .entry(seed)
            .or_insert_with(|| quantize_int8(vector(seed)));
        chunk.execute([id]).unwrap();
        insert.execute((id, bytes.as_slice())).unwrap();
    }
}

fn unfiltered() -> SearchOptions {
    SearchOptions {
        include_automated: true,
        ..SearchOptions::default()
    }
}

fn squared_distances(hits: Vec<VecHit>) -> Vec<VecHit> {
    hits.into_iter()
        .map(|(session, id, distance)| (session, id, distance.powi(2).round()))
        .collect()
}

#[test]
fn scanning_the_vector_blocks_returns_the_same_chunks_as_the_vec0_query() {
    let conn = open_db(":memory:".as_ref()).unwrap();
    let tx = conn.unchecked_transaction().unwrap();
    for session in 0..40 {
        tx.seed_session(&format!("s{session}"));
    }
    tx.batch(
        "UPDATE sessions SET session_type = 'automated' WHERE CAST(substr(session_id, 2) AS INTEGER) % 3 = 0;
         UPDATE sessions SET project = '/rare' WHERE session_id = 's5'",
    );
    store_chunks(&tx, 1..=4200);
    tx.batch(
        "DELETE FROM vec_chunks WHERE rowid BETWEEN 1025 AND 2048 OR rowid % 11 = 0;
         DELETE FROM qa_chunks WHERE id BETWEEN 1025 AND 2048 OR id % 11 = 0;
         UPDATE qa_chunks SET embedded = 0 WHERE id % 13 = 0;
         DELETE FROM qa_chunks WHERE id % 17 = 0",
    );
    store_chunks(&tx, (1025..=1200).rev().filter(|id| id % 11 != 0));
    store_chunks(&tx, [0]);
    tx.commit().unwrap();
    conn.assert_count("vec_chunks_chunks", 4);

    for opts in [
        unfiltered(),
        SearchOptions::default(),
        SearchOptions {
            project: Some("/rare".into()),
            ..unfiltered()
        },
        SearchOptions {
            project: Some("/missing".into()),
            ..unfiltered()
        },
        SearchOptions {
            current: CurrentSession::Exclude("s1".into()),
            ..unfiltered()
        },
    ] {
        for seed in [0, 4, 100, 101] {
            let nearest = NearestChunks::new(&conn, &opts, vector(seed), 0);
            assert!(nearest.scanned.is_some());
            for k in [1, 20, 300, 4096] {
                assert_eq!(
                    squared_distances(nearest.first(k).unwrap()),
                    squared_distances(nearest.query_vec0(k).unwrap()),
                    "{opts:?} seed={seed} k={k}"
                );
            }
        }
    }
}

#[test]
fn a_table_with_another_distance_is_left_to_the_vec0_query() {
    let (_dir, conn) = setup_test_db();
    conn.batch(&format!(
        "DROP TABLE vec_chunks;
         CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding INT8[{EMBEDDING_DIMS}] distance_metric=L1)"
    ));
    let along = |values: &[f32]| {
        let mut vector = vec![0.0; EMBEDDING_DIMS];
        for (cell, value) in vector.iter_mut().zip(values) {
            *cell = value / INT8_SCALE;
        }
        vector
    };
    conn.seed_session("s1");
    for (id, values) in [(1, &[30.0, 30.0][..]), (2, &[50.0])] {
        conn.seed_chunk(id, "");
        conn.seed_chunk_vector(id, &along(values));
    }
    let nearest = NearestChunks::new(&conn, &unfiltered(), along(&[]), 0);
    let ids: Vec<_> = nearest.first(2).unwrap().iter().map(|hit| hit.1).collect();
    assert_eq!(ids, [2, 1]);
}

#[test]
fn a_damaged_vector_block_is_an_error_instead_of_fewer_results() {
    let keep = |slots: usize| {
        format!(
            "UPDATE vec_chunks_chunks SET validity = substr(validity, 1, {slots} / 8), rowids = substr(rowids, 1, {slots} * 8) WHERE chunk_id = 1;
             UPDATE vec_chunks_vector_chunks00 SET vectors = substr(vectors, 1, {slots} * {EMBEDDING_DIMS}) WHERE rowid = 1"
        )
    };
    for damage in [
        "DELETE FROM vec_chunks_vector_chunks00 WHERE rowid = 1",
        "UPDATE vec_chunks_vector_chunks00 SET vectors = substr(vectors, 1, 5120) WHERE rowid = 1",
        "UPDATE vec_chunks_chunks SET rowids = CAST(rowids || x'00' AS BLOB) WHERE chunk_id = 1",
        "UPDATE vec_chunks_chunks SET validity = substr(validity, 1, 64) WHERE chunk_id = 1",
        &keep(512),
        &keep(0),
    ] {
        let (_dir, conn) = setup_test_db();
        let tx = conn.unchecked_transaction().unwrap();
        store_chunks(&tx, 1..=20);
        tx.batch(damage);
        tx.commit().unwrap();
        let nearest = NearestChunks::new(&conn, &unfiltered(), vector(0), 0);
        assert!(nearest.first(10).is_err(), "{damage}");
    }
}

#[test]
fn a_chunk_whose_row_is_gone_is_left_out() {
    let (_dir, conn) = setup_test_db();
    store_chunks(&conn, 1..=3);
    let nearest = NearestChunks::new(&conn, &unfiltered(), vector(0), 0);
    conn.batch("DELETE FROM qa_chunks WHERE id = 2");
    assert_eq!(
        squared_distances(nearest.first(3).unwrap()),
        squared_distances(nearest.query_vec0(3).unwrap())
    );
}
