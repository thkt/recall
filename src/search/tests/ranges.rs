use super::*;
use crate::embedding::{ChunkedEmbedding, EmbedError, EmbedOptions};

fn set_range(conn: &Connection, sid: &str, lo: Option<i64>, hi: Option<i64>) {
    conn.execute(
        "UPDATE sessions SET message_rowid_lo = ?2, message_rowid_hi = ?3 WHERE session_id = ?1",
        rusqlite::params![sid, lo, hi],
    )
    .unwrap();
}

fn record_message_ranges(conn: &Connection) {
    conn.execute_batch(
        "UPDATE sessions SET message_rowid_lo = r.lo, message_rowid_hi = r.hi \
             FROM (SELECT session_id, min(rowid) AS lo, max(rowid) AS hi \
                   FROM messages GROUP BY session_id) AS r \
             WHERE r.session_id = sessions.session_id; \
         UPDATE sessions SET message_rowid_lo = 1, message_rowid_hi = 0 \
             WHERE message_rowid_lo IS NULL;",
    )
    .unwrap();
    assert!(
        matches!(
            MessageSessions::load(conn).unwrap(),
            MessageSessions::RowidRanges(_)
        ),
        "the search must resolve sessions from the stored ranges"
    );
}

type Seen = (Vec<(String, String, Option<i64>)>, bool, bool);

fn seen(outcome: SearchOutcome) -> Seen {
    (
        outcome
            .results
            .into_iter()
            .map(|r| (r.session.session_id, r.excerpt, r.chunk_id))
            .collect(),
        outcome.vec_degraded,
        outcome.results_incomplete,
    )
}

fn sorted_ids(seen: &Seen) -> Vec<&str> {
    let mut ids: Vec<&str> = seen.0.iter().map(|(sid, _, _)| sid.as_str()).collect();
    ids.sort_unstable();
    ids
}

fn run(conn: &Connection, query: &str, opts: &SearchOptions, hybrid: bool) -> Seen {
    let embedder = MockEmbedder::new();
    let embedder: Option<&dyn Embed> = if hybrid { Some(&embedder) } else { None };
    seen(search_with_embedder(conn, query, opts, embedder).unwrap())
}

fn seed_corpus(conn: &Connection) {
    insert_session(conn, "chunked", "claude", "/proj/a", NOW_MS);
    let padded = insert_message(
        conn,
        "chunked",
        "user",
        "authentication alpha padded with many extra filler words here to lower its relevance",
    );
    let best = insert_message(conn, "chunked", "user", "authentication beta");
    insert_chunk_over(conn, 1, "chunked", "ALPHA_CHUNK_BODY", padded, padded);
    insert_chunk_over(conn, 2, "chunked", "BETA_CHUNK_BODY", best, best);

    insert_session(
        conn,
        "snippet",
        "codex",
        "/proj/b",
        NOW_MS - 30 * MS_PER_DAY,
    );
    insert_message(conn, "snippet", "user", "authentication flow discussion");

    insert_session(conn, "automated", "claude", "/proj/a", NOW_MS);
    insert_message(conn, "automated", "user", "authentication automated run");
    set_session_type(conn, "automated", "automated");

    insert_session(conn, "touched", "claude", "/proj/a", NOW_MS);
    insert_message(conn, "touched", "user", "authentication with gateway notes");
    seed_session_file(conn, "touched", "/proj/a/src/lib.rs");

    insert_session(conn, "vector", "claude", "/proj/a", NOW_MS);
    insert_message(conn, "vector", "user", "unrelated weather topic");
    insert_chunk(conn, 10, "vector", "authentication");

    insert_session(conn, "vector-gateway", "claude", "/proj/a", NOW_MS);
    insert_message(conn, "vector-gateway", "user", "weather gateway topic");
    insert_chunk(conn, 11, "vector-gateway", "authentication");
}

fn observe_corpus(conn: &Connection) -> (Vec<Seen>, [usize; 2]) {
    let with = |f: fn(&mut SearchOptions)| {
        let mut opts = at_now();
        f(&mut opts);
        opts
    };
    let in_b = with(|o| o.project = Some("/proj/b".into()));
    let counts = [at_now(), in_b.clone()]
        .map(|opts| count_excluded_automated(conn, Some("authentication"), &opts).unwrap());
    let searches = [
        ("authentication", at_now()),
        ("authentication", with(|o| o.include_automated = true)),
        ("authentication", in_b),
        ("authentication", with(|o| o.days = Some(7))),
        ("authentication", with(|o| o.source = Some(Source::Codex))),
        ("authentication", with(|o| o.file = Some("lib.rs".into()))),
        (
            "authentication",
            with(|o| o.current = CurrentSession::Exclude("snippet".into())),
        ),
        (
            "authentication",
            with(|o| o.current = CurrentSession::Only("chunked".into())),
        ),
        ("authentication NOT gateway", at_now()),
    ];
    let mut results = Vec::new();
    for hybrid in [false, true] {
        for (query, opts) in &searches {
            results.push(run(conn, query, opts, hybrid));
        }
    }
    (results, counts)
}

#[test]
fn complete_invalid_and_legacy_ranges_preserve_search_results_and_excluded_counts() {
    let (dir, conn) = setup_test_db();
    seed_corpus(&conn);
    let baseline = observe_corpus(&conn);
    record_message_ranges(&conn);
    assert_eq!(observe_corpus(&conn), baseline);
    let (results, counts) = &baseline;
    assert_eq!(*counts, [1, 0]);
    let keyword: Vec<Vec<&str>> = results[..9].iter().map(sorted_ids).collect();
    assert_eq!(
        keyword,
        [
            vec!["chunked", "snippet", "touched"],
            vec!["automated", "chunked", "snippet", "touched"],
            vec!["snippet"],
            vec!["chunked", "touched"],
            vec!["snippet"],
            vec!["touched"],
            vec!["chunked", "touched"],
            vec!["chunked"],
            vec!["chunked", "snippet"],
        ]
    );
    assert_eq!(
        sorted_ids(&results[9]),
        ["chunked", "snippet", "touched", "vector", "vector-gateway"]
    );
    assert_eq!(sorted_ids(&results[17]), ["chunked", "snippet", "vector"]);
    let excerpt = |sid: &str| {
        results[0]
            .0
            .iter()
            .find(|(s, _, _)| s == sid)
            .map(|(_, excerpt, chunk)| (excerpt.clone(), *chunk))
            .unwrap()
    };
    assert_eq!(excerpt("chunked"), ("BETA_CHUNK_BODY".to_owned(), Some(2)));
    assert_eq!(
        excerpt("snippet"),
        ("**authentication** flow di...".to_owned(), None)
    );
    for row in [
        "(x'0102', 1, 0)",
        "(NULL, 3, 4)",
        "(CAST(x'ff' AS TEXT), 3, 4)",
        "('text-range', 'one', 'zero')",
        "('real-range', 1.5, 2.5)",
        "('real-end', 1, 2.5)",
    ] {
        conn.execute(
            &format!(
                "INSERT INTO sessions (session_id, message_rowid_lo, message_rowid_hi) VALUES {row}"
            ),
            [],
        )
        .unwrap();
        let inserted = conn.last_insert_rowid();
        assert!(
            matches!(
                MessageSessions::load(&conn).unwrap(),
                MessageSessions::StoredPerRow
            ),
            "{row}"
        );
        assert_eq!(observe_corpus(&conn), baseline, "{row}");
        assert_eq!(
            conn.execute("DELETE FROM sessions WHERE rowid=?1", [inserted])
                .unwrap(),
            1
        );
    }

    conn.execute_batch(
        "ALTER TABLE sessions DROP COLUMN message_rowid_lo; \
         ALTER TABLE sessions DROP COLUMN message_rowid_hi;",
    )
    .unwrap();
    drop(conn);

    let (conn, _) = open_db_readonly(&dir.path().join("test.db")).unwrap();
    assert!(
        !table_def(&conn, "sessions")
            .unwrap()
            .unwrap()
            .contains("message_rowid_lo")
    );
    assert!(matches!(
        MessageSessions::load(&conn).unwrap(),
        MessageSessions::StoredPerRow
    ));
    assert_eq!(observe_corpus(&conn), baseline);
}

#[test]
fn search_uses_the_sole_range_owner_or_the_id_stored_on_the_message() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "holder", "claude", "/proj", NOW_MS);
    insert_session(&conn, "writer", "claude", "/proj", NOW_MS);
    let first = insert_message(&conn, "holder", "user", "plain words");
    let stray = insert_message(&conn, "writer", "user", "zebra crossing");
    set_range(&conn, "holder", Some(first), Some(stray));
    for (lo, hi, use_ranges, expected_id) in [
        (Some(1), Some(0), true, "holder"),
        (Some(stray), Some(stray), true, "writer"),
        (Some(stray), None, false, "writer"),
    ] {
        set_range(&conn, "writer", lo, hi);
        assert_eq!(
            matches!(
                MessageSessions::load(&conn).unwrap(),
                MessageSessions::RowidRanges(_)
            ),
            use_ranges
        );
        let seen = run(&conn, "zebra", &at_now(), false);
        assert_eq!(sorted_ids(&seen), [expected_id]);
    }
}

#[test]
fn a_match_without_a_session_row_outside_every_range_still_marks_the_results_incomplete() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "valid", "claude", "/proj", NOW_MS - 365 * MS_PER_DAY);
    insert_message(&conn, "valid", "user", "authentication notes");
    record_message_ranges(&conn);
    insert_message(&conn, "ghost", "user", "authentication notes kept");

    let seen = run(
        &conn,
        "authentication",
        &SearchOptions {
            limit: 1,
            include_automated: true,
            ..at_now()
        },
        false,
    );

    assert_eq!(sorted_ids(&seen), ["valid"]);
    assert!(
        seen.2,
        "the ghost session could rank first, so results are incomplete"
    );
}

struct WritesDuringEmbedding<'a> {
    db_path: &'a Path,
    inner: MockEmbedder,
}

impl Embed for WritesDuringEmbedding<'_> {
    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let writer = open_db(self.db_path).unwrap();
        let rowid = insert_message(&writer, "vector", "user", "beta reference");
        set_range(&writer, "vector", Some(rowid - 1), Some(rowid));
        self.inner.embed_query(text)
    }

    fn embed_document(&self, text: &str) -> Result<ChunkedEmbedding, EmbedError> {
        self.inner.embed_document(text)
    }

    fn embed_documents_batch(
        &self,
        texts: &[&str],
        options: &EmbedOptions,
    ) -> Result<Vec<ChunkedEmbedding>, EmbedError> {
        self.inner.embed_documents_batch(texts, options)
    }
}

#[test]
fn a_search_reads_the_ranges_and_every_match_from_the_index_as_it_was_when_it_began() {
    let (dir, conn) = setup_test_db();
    insert_session(&conn, "text-hit", "claude", "/proj", NOW_MS);
    insert_message(&conn, "text-hit", "user", "alpha notes");
    insert_session(&conn, "vector", "claude", "/proj", NOW_MS);
    insert_message(&conn, "vector", "user", "weather topic");
    insert_chunk(&conn, 1, "vector", "alpha");
    record_message_ranges(&conn);
    let embedder = WritesDuringEmbedding {
        db_path: &dir.path().join("test.db"),
        inner: MockEmbedder::new(),
    };

    let outcome =
        search_with_embedder(&conn, "alpha NOT beta", &at_now(), Some(&embedder)).unwrap();

    let mut ids: Vec<&str> = outcome
        .results
        .iter()
        .map(|r| r.session.session_id.as_str())
        .collect();
    ids.sort_unstable();
    assert_eq!(
        ids,
        ["text-hit", "vector"],
        "a NOT match committed after the search began must not drop the vector-only session"
    );
    let after: i64 = conn
        .query_row(
            "SELECT count(*) FROM messages WHERE messages MATCH 'beta'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(after, 1, "the write the embedder made is committed");
}

const NOT_UTF8_TEXT_SESSION_IDS: [&str; 4] = ["42", "4.5", "x'0102'", "CAST(x'ff' AS TEXT)"];

fn add_message_with_stored_session_id(conn: &Connection, literal: &str, text: &str) {
    conn.execute(
        &format!("INSERT INTO messages (session_id, role, text) VALUES ({literal}, 'user', ?1)"),
        [text],
    )
    .unwrap();
}

fn seed_automated_and_valid(conn: &Connection) {
    insert_session(conn, "valid", "claude", "/proj", NOW_MS);
    insert_message(conn, "valid", "user", "authentication notes");
    insert_session(conn, "automated", "claude", "/proj", NOW_MS);
    insert_message(conn, "automated", "user", "authentication automated run");
    set_session_type(conn, "automated", "automated");
}

#[test]
fn a_match_whose_session_id_is_not_utf8_text_marks_the_results_incomplete_with_or_without_the_automated_filter()
 {
    for literal in NOT_UTF8_TEXT_SESSION_IDS {
        let (_dir, conn) = setup_test_db();
        seed_automated_and_valid(&conn);
        add_message_with_stored_session_id(&conn, literal, "authentication stray");
        let included = SearchOptions {
            include_automated: true,
            ..at_now()
        };
        let observe = |conn: &Connection| {
            (
                run(conn, "authentication", &at_now(), false),
                run(conn, "authentication", &included, false),
                count_excluded_automated(conn, Some("authentication"), &at_now())
                    .map_err(|e| e.to_string()),
            )
        };

        let without_ranges = observe(&conn);
        record_message_ranges(&conn);
        let with_ranges = observe(&conn);

        assert_eq!(sorted_ids(&without_ranges.0), ["valid"], "{literal}");
        assert!(without_ranges.0.2, "{literal} under the default filters");
        assert_eq!(
            sorted_ids(&without_ranges.1),
            ["automated", "valid"],
            "{literal}"
        );
        assert!(without_ranges.1.2, "{literal} with --include-automated");
        assert_eq!(
            without_ranges.2,
            Ok(1),
            "the automated count leaves out the {literal} row"
        );
        assert_eq!(with_ranges, without_ranges, "{literal}");
    }
}

#[test]
fn a_search_whose_only_match_has_a_session_id_that_is_not_utf8_text_succeeds_and_marks_the_results_incomplete()
 {
    for literal in NOT_UTF8_TEXT_SESSION_IDS {
        let (_dir, conn) = setup_test_db();
        insert_session(&conn, "valid", "claude", "/proj", NOW_MS);
        insert_message(&conn, "valid", "user", "unrelated notes");
        add_message_with_stored_session_id(&conn, literal, "authentication stray");

        let outcome = search_with_embedder(&conn, "authentication", &at_now(), None);

        assert_eq!(
            outcome.map(seen).map_err(|e| e.to_string()),
            Ok((Vec::new(), false, true)),
            "{literal}"
        );
    }
}

#[test]
fn a_not_operand_matching_a_row_whose_session_id_is_not_utf8_text_keeps_the_vector_only_session() {
    for literal in NOT_UTF8_TEXT_SESSION_IDS {
        let (_dir, conn) = setup_test_db();
        insert_session(&conn, "text-hit", "claude", "/proj", NOW_MS);
        insert_message(&conn, "text-hit", "user", "alpha notes");
        insert_session(&conn, "vector", "claude", "/proj", NOW_MS);
        insert_message(&conn, "vector", "user", "weather topic");
        insert_chunk(&conn, 1, "vector", "alpha");
        add_message_with_stored_session_id(&conn, literal, "beta stray");

        let seen = run(&conn, "alpha NOT beta", &at_now(), true);

        assert_eq!(sorted_ids(&seen), ["text-hit", "vector"], "{literal}");
        assert!(
            !seen.1,
            "the NOT filter on {literal} must not degrade the search"
        );
    }
}
