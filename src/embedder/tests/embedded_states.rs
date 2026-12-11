use super::*;
use crate::db::{ChunkRemoval, json_ids};
use stateright::{Checker, Model, Property};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Chunk {
    Absent,
    Pending,
    Embedded,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Action {
    Insert(usize),
    EmbedPending,
    RollBackSave,
    Resave(usize),
    RemoveSession(usize),
    RemoveUnmatched(usize),
}

const IDS: [i64; 2] = [1, 2];

fn insert(conn: &Connection, at: usize) {
    conn.run(
        "INSERT INTO qa_chunks (id, session_id, content) VALUES (?1, ?2, ?3)",
        (IDS[at], format!("s{at}"), format!("chunk {at}")),
    );
}

fn save(conn: &mut Connection, ids: &[i64]) -> usize {
    let mut identities: Vec<PendingIdentity> = read_rows(
        conn,
        "SELECT id, generation, length(CAST(content AS BLOB)) FROM qa_chunks ORDER BY id",
        [],
        |row| {
            Ok(PendingIdentity {
                id: row.get(0)?,
                generation: row.get(1)?,
                bytes: row.get(2)?,
            })
        },
    )
    .unwrap();
    identities.retain(|identity| ids.contains(&identity.id));
    let chunks = load_page(conn, &identities).unwrap();
    let vectors: Vec<_> = chunks.iter().map(|_| vec![0.0; EMBEDDING_DIMS]).collect();
    save_embeddings(conn, &chunks, &vectors).unwrap()
}

fn remove(conn: &mut Connection, removal: ChunkRemoval) {
    let tx = conn.transaction().unwrap();
    assert_eq!(removal.execute(&tx).unwrap(), 1);
    tx.commit().unwrap();
}

fn stored(conn: &Connection) -> [Chunk; 2] {
    let mut owned_vectors = 0;
    let chunks = IDS.map(|id| {
        let embedded: Option<i64> = conn
            .query_row(
                "SELECT embedded FROM qa_chunks WHERE id = ?1",
                [id],
                |row| row.get(0),
            )
            .optional()
            .unwrap();
        let vectors: i64 = conn.scalar("SELECT count(*) FROM vec_chunks WHERE rowid = ?1", [id]);
        owned_vectors += vectors;
        match embedded {
            Some(1) => {
                assert_eq!(vectors, 1, "chunk {id}");
                Chunk::Embedded
            }
            Some(0) => {
                assert_eq!(vectors, 0, "chunk {id}");
                Chunk::Pending
            }
            None => {
                assert_eq!(vectors, 0, "chunk {id}");
                Chunk::Absent
            }
            Some(other) => panic!("chunk {id} records embedded = {other}"),
        }
    });
    conn.assert_count("vec_chunks", owned_vectors);
    let pending: Vec<i64> = IDS
        .into_iter()
        .zip(chunks)
        .filter_map(|(id, chunk)| (chunk == Chunk::Pending).then_some(id))
        .collect();
    assert_eq!(pending_count(conn).unwrap(), pending.len());
    let mut snapshot: Vec<i64> = pending_snapshot(conn)
        .unwrap()
        .iter()
        .map(|identity| identity.id)
        .collect();
    snapshot.sort_unstable();
    assert_eq!(snapshot, pending);
    chunks
}

struct EmbeddedChunks;

impl Model for EmbeddedChunks {
    type State = [Chunk; 2];
    type Action = Action;

    fn init_states(&self) -> Vec<Self::State> {
        vec![[Chunk::Absent; 2]]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Action>) {
        if state.contains(&Chunk::Pending) {
            actions.extend([Action::EmbedPending, Action::RollBackSave]);
        }
        for (at, chunk) in state.iter().enumerate() {
            match chunk {
                Chunk::Absent => actions.push(Action::Insert(at)),
                Chunk::Pending => {
                    actions.extend([Action::RemoveSession(at), Action::RemoveUnmatched(at)]);
                }
                Chunk::Embedded => actions.extend([
                    Action::Resave(at),
                    Action::RemoveSession(at),
                    Action::RemoveUnmatched(at),
                ]),
            }
        }
    }

    fn next_state(&self, state: &Self::State, action: Action) -> Option<Self::State> {
        let (_dir, mut conn) = setup_test_db();
        let ids_in = |wanted: Chunk| -> Vec<i64> {
            IDS.into_iter()
                .zip(state)
                .filter_map(|(id, chunk)| (*chunk == wanted).then_some(id))
                .collect()
        };
        for (at, chunk) in state.iter().enumerate() {
            if *chunk != Chunk::Absent {
                insert(&conn, at);
            }
        }
        let embedded = ids_in(Chunk::Embedded);
        assert_eq!(save(&mut conn, &embedded), embedded.len());
        assert_eq!(stored(&conn), *state);

        let mut next = *state;
        match action {
            Action::Insert(at) => {
                insert(&conn, at);
                next[at] = Chunk::Pending;
            }
            Action::EmbedPending => {
                let result = embed_pending(&mut conn, &MockEmbedder::new());
                assert_eq!(result.unwrap().embedded, ids_in(Chunk::Pending).len());
                next = next.map(|chunk| match chunk {
                    Chunk::Pending => Chunk::Embedded,
                    other => other,
                });
            }
            Action::RollBackSave => {
                conn.batch(
                    "CREATE TEMP TRIGGER reject_save BEFORE UPDATE OF embedded ON qa_chunks
                     BEGIN SELECT RAISE(ABORT, 'rejected save'); END;",
                );
                assert!(embed_pending(&mut conn, &MockEmbedder::new()).is_err());
            }
            Action::Resave(at) => assert_eq!(save(&mut conn, &[IDS[at]]), 1),
            Action::RemoveSession(at) => {
                remove(&mut conn, ChunkRemoval::Session(&format!("s{at}")));
                next[at] = Chunk::Absent;
            }
            Action::RemoveUnmatched(at) => {
                let removal = ChunkRemoval::Unmatched {
                    ids: &json_ids([IDS[at]].into_iter()),
                    has_vectors: state[at] == Chunk::Embedded,
                };
                remove(&mut conn, removal);
                next[at] = Chunk::Absent;
            }
        }
        assert_eq!(stored(&conn), next, "{action:?} from {state:?}");
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![Property::sometimes(
            "a pending chunk beside an embedded chunk",
            |_, state: &[Chunk; 2]| *state == [Chunk::Pending, Chunk::Embedded],
        )]
    }
}

#[test]
fn a_chunk_is_marked_embedded_exactly_while_one_vector_has_its_id() {
    let checker = EmbeddedChunks
        .checker()
        .finish_when(stateright::HasDiscoveries::AnyFailures)
        .spawn_bfs()
        .join();
    checker.assert_properties();
    assert_eq!(checker.unique_state_count(), 9);
}
