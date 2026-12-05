use super::*;
use stateright::{Checker, Model, Property};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Session {
    has_question: bool,
    current: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Action {
    Parse(bool),
    Chunk,
    AppendQuestion,
    FailCommit,
}

struct ChunkPass;

impl Model for ChunkPass {
    type State = Session;
    type Action = Action;

    fn init_states(&self) -> Vec<Session> {
        [false, true]
            .map(|has_question| Session {
                has_question,
                current: false,
            })
            .into()
    }

    fn actions(&self, state: &Session, actions: &mut Vec<Action>) {
        actions.extend([Action::Parse(false), Action::Parse(true)]);
        if !state.current {
            actions.extend([Action::Chunk, Action::FailCommit]);
        } else if !state.has_question {
            actions.push(Action::AppendQuestion);
        }
    }

    fn next_state(&self, state: &Session, action: Action) -> Option<Session> {
        let (log, mut db) = SessionLogs::with_index("claude", "s1.jsonl");
        let write = |question| {
            let turn = if question {
                FRESHNESS_QUESTION
            } else {
                FRESHNESS_ANSWER
            };
            fs::write(&log.file, turn).unwrap();
        };
        let commit_chunks = |db: &mut Connection, has_question: bool| {
            assert_chunk_pass(db, 1, usize::from(!has_question), usize::from(has_question));
            let expected = has_question.then_some("original question");
            assert_eq!(db.strings(CHUNK_CONTENT), expected.as_slice());
        };
        write(state.has_question);
        assert_eq!(log.opts(false).scan(&mut db, true).indexed, 1);
        if state.current {
            commit_chunks(&mut db, state.has_question);
            drop(db);
            db = log.open_index();
            assert_eq!(log.opts(false).scan(&mut db, true).indexed, 0);
            assert_chunk_pass(&mut db, 0, 0, 0);
        }

        let mut next = *state;
        match action {
            Action::Parse(question) => {
                write(question);
                log.opts(true).scan(&mut db, true);
                next.has_question = question;
                next.current = false;
            }
            Action::Chunk | Action::AppendQuestion => {
                if action == Action::AppendQuestion {
                    append_log(&log.file, FRESHNESS_QUESTION);
                    assert_eq!(log.opts(false).scan(&mut db, true).indexed, 1);
                    next.has_question = true;
                }
                commit_chunks(&mut db, next.has_question);
                next.current = true;
            }
            Action::FailCommit => assert_chunk_rollback(&mut db, 1),
        }
        let tx = db.transaction().unwrap();
        let marker = tx.scalar::<i64>(
            "SELECT chunks_indexed FROM sessions WHERE session_id = 's1'",
            [],
        );
        assert_eq!(marker, if next.current { 2 } else { -2 });
        let reusable = next.current && next.has_question;
        tx.assert_count("qa_chunks", i64::from(reusable));
        assert_eq!(
            chunk_state::has_current_chunks(&tx, "s1").unwrap(),
            reusable
        );
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![
            Property::sometimes("current with zero chunks", |_, s: &Session| {
                s.current && !s.has_question
            }),
            Property::sometimes("current with reusable chunks", |_, s: &Session| {
                s.current && s.has_question
            }),
        ]
    }
}

#[test]
fn parse_chunk_and_rollback_preserve_the_marker_and_owned_chunks() {
    let checker = ChunkPass
        .checker()
        .finish_when(stateright::HasDiscoveries::AnyFailures)
        .spawn_bfs()
        .join();
    checker.assert_properties();
    assert_eq!(checker.unique_state_count(), 4);
}
