use super::*;
use crate::db::{execute_rows, setup_test_db};
use crate::fts_query::Query;
use crate::search::message_sessions::TextHits;
use crate::test_support::TestSql as _;
use std::iter;

const ALPHABET: [&str; 6] = ["a", "U", "認", "証", "\0", " "];

fn every_text_up_to_four_characters() -> Vec<String> {
    iter::successors(Some(vec![String::new()]), |shorter| {
        let longer = shorter
            .iter()
            .flat_map(|text| ALPHABET.map(|next| format!("{text}{next}")));
        Some(longer.collect())
    })
    .skip(1)
    .take(4)
    .flatten()
    .collect()
}

fn store_alternating_turns(conn: &Connection, texts: &[String]) {
    let tx = conn.unchecked_transaction().unwrap();
    let rows = texts.iter().enumerate().map(|(i, text)| {
        let role = ["user", "assistant"][i % 2];
        (format!("s{}", i / 6), role, text)
    });
    let sql = "INSERT INTO messages(session_id, role, text) VALUES (?1, ?2, ?3)";
    execute_rows(&mut tx.prepare(sql).unwrap(), rows).unwrap();
    tx.commit().unwrap();
}

fn hits(conn: &Connection, query: &Query, question: Option<&str>) -> Vec<(String, i64, usize)> {
    let mut hits = TextHits::default();
    match query {
        Query::Turn(terms) => hits.collect_turns(conn, terms).unwrap(),
        Query::Text { keyword, .. } => hits.collect_matches(conn, keyword, question),
        _ => panic!("a text query"),
    }
    assert!(hits.first_error.is_none(), "{:?}", hits.first_error);
    let mut rows: Vec<_> = hits
        .sessions
        .into_iter()
        .map(|(id, hit)| (id, hit.row, hit.branch))
        .collect();
    rows.sort();
    rows
}

fn is_narrowed(conn: &Connection, text: &str) -> bool {
    let Query::Text { keyword, .. } = Query::parse(Some(text)).unwrap() else {
        panic!("a text query");
    };
    keyword
        .iter()
        .all(|query| narrow_scan(conn, query) != *query)
}

#[test]
fn narrowed_short_terms_find_the_same_messages_as_reading_every_message() {
    let (_dir, conn) = setup_test_db();
    store_alternating_turns(&conn, &every_text_up_to_four_characters());
    store_alternating_turns(&conn, &vec!["filler".to_owned(); 6_000]);
    let narrowed = [
        "認証",
        "au",
        "AU",
        "u認",
        "証",
        "認証 ua",
        "認証 OR au",
        "認証 OR aua",
        "認証 NOT 証a",
        "(認証 OR au) AND 証",
        "(認証 AND (au OR 証a)) OR (ua AND 証)",
    ];
    let read_in_full = ["\" 認\"", "認証 OR \"a \""];
    let turns = ["認証 au", "認 証 u"];
    let run = |narrows: bool| {
        for query in narrowed {
            assert_eq!(is_narrowed(&conn, query), narrows, "{query}");
        }
        let mut found = Vec::new();
        for query in narrowed.iter().chain(&read_in_full) {
            assert!(narrows || !is_narrowed(&conn, query), "{query}");
            let parsed = Query::parse(Some(query)).unwrap();
            for question in [None, Some("認証"), Some("a")] {
                found.push((*query, question, hits(&conn, &parsed, question)));
            }
        }
        for query in turns {
            found.push((query, None, hits(&conn, &Query::turn(query).unwrap(), None)));
        }
        found
    };
    let with_index = run(true);
    assert!(with_index.iter().any(|(.., hits)| !hits.is_empty()));
    conn.batch("DROP INDEX idx_messages_tail");
    assert_eq!(with_index, run(false));
}

#[test]
fn symbols_and_terms_used_more_often_than_there_are_messages_are_matched_by_reading_everything() {
    let (_dir, conn) = setup_test_db();
    let mut texts = vec!["filler".to_owned(); 4];
    texts.extend(["認証する", "x->y", &"ログ出力 ".repeat(8)].map(str::to_owned));
    store_alternating_turns(&conn, &texts);
    for (query, narrowed) in [
        ("認証", true),
        ("ログ", false),
        ("認証 ログ", true),
        ("認証 OR ログ", false),
        ("->", false),
        ("認証 ->", true),
        ("認証 OR ->", false),
        ("\"é\"", false),
    ] {
        assert_eq!(is_narrowed(&conn, query), narrowed, "{query}");
    }
}

#[test]
fn every_text_route_looks_up_short_terms_before_reading_messages() {
    for (query, question) in [
        (Query::parse(Some("認証")).unwrap(), None),
        (Query::parse(Some("認証する")).unwrap(), Some("証")),
        (Query::turn("認証 証").unwrap(), None),
    ] {
        let (_dir, conn) = setup_test_db();
        store_alternating_turns(&conn, &["認証".to_owned(), "認証する".to_owned()]);
        hits(&conn, &query, question);
        conn.assert_count("temp.sqlite_master WHERE name = 'trigram_uses'", 1);
    }
}

#[test]
fn a_failed_lookup_and_the_longest_accepted_query_still_match_by_reading_every_message() {
    let (_dir, conn) = setup_test_db();
    store_alternating_turns(&conn, &["認証 ->".to_owned(), "認証".to_owned()]);
    store_alternating_turns(&conn, &vec!["filler".to_owned(); 6]);
    let long = format!("認証 {}", "\"->\" ".repeat(990));
    let parsed = Query::parse(Some(&long)).unwrap();
    assert_eq!(hits(&conn, &parsed, None), [("s0".to_owned(), 1, 0)]);

    assert!(is_narrowed(&conn, "認証"));
    conn.batch("DROP TABLE temp.trigram_counts; CREATE TEMP TABLE trigram_counts (unrelated);");
    assert!(!is_narrowed(&conn, "認証"));
    let parsed = Query::parse(Some("認証")).unwrap();
    assert_eq!(hits(&conn, &parsed, None), [("s0".to_owned(), 1, 0)]);
}

#[test]
fn terms_found_in_most_messages_are_matched_by_reading_everything_and_rare_terms_are_looked_up() {
    let rare = "認証は未確認";
    let common = ["設計です", "設計ですよ", "\0です"];
    let mixed = [common[0], common[1]];
    for texts in [&common[..1], &common[1..2], &common[2..], &mixed] {
        let (_dir, conn) = setup_test_db();
        let mut messages: Vec<_> = texts
            .iter()
            .cycle()
            .take(99)
            .map(ToString::to_string)
            .collect();
        messages.push(rare.to_owned());
        store_alternating_turns(&conn, &messages);
        let expect = |renumbered: bool| {
            assert!(!is_narrowed(&conn, "です"), "{texts:?} {renumbered}");
            if texts != &common[2..] {
                for query in ["認証", "確認", "です 確認", "です 認証"] {
                    assert!(is_narrowed(&conn, query), "{query} {texts:?} {renumbered}");
                }
            }
        };
        expect(false);
        conn.batch(
            "INSERT INTO messages(rowid, session_id, role, text) VALUES (100000, 's', 'user', 'last')",
        );
        expect(true);
    }
}

#[test]
fn common_endings_do_not_crowd_out_a_rare_term() {
    let (_dir, conn) = setup_test_db();
    let mut texts: Vec<_> = ["設計です", "行きます", "完了した"]
        .into_iter()
        .cycle()
        .take(99)
        .map(str::to_owned)
        .collect();
    texts.push("認証のことです".to_owned());
    store_alternating_turns(&conn, &texts);
    assert!(is_narrowed(&conn, "です ます した 認証"));
    assert!(is_narrowed(&conn, "認証 AND (です OR 設計です)"));
}

#[test]
fn sparse_message_ids_do_not_disable_short_term_lookups() {
    let (_dir, conn) = setup_test_db();
    conn.batch(
        "INSERT INTO messages(rowid, session_id, role, text) VALUES
         (0, 'a', 'user', '設計です'), (1, 'b', 'user', '設計です'),
         (2, 'c', 'user', '設計です'), (9223372036854775807, 'd', 'user', '認証あり')",
    );
    assert!(!is_narrowed(&conn, "です"));
    assert!(is_narrowed(&conn, "認証"));
    let query = Query::parse(Some("認証")).unwrap();
    assert_eq!(hits(&conn, &query, None), [("d".to_owned(), i64::MAX, 0)]);
}

#[test]
fn two_character_endings_use_index_lookups_for_every_ascii_case() {
    let (_dir, conn) = setup_test_db();
    let samples = ["ab", "aB", "Ab", "AB", "認a", "認A", "認証", "認証\0末尾"];
    store_alternating_turns(&conn, &samples.map(str::to_owned));
    store_alternating_turns(&conn, &vec!["filler".to_owned(); 64]);
    for (term, expected) in [
        ("Ab", &[1, 2, 3, 4, 8][..]),
        ("認a", &[5, 6, 8]),
        ("認証", &[7, 8]),
    ] {
        let clauses = [vec![term.to_owned()]];
        let mut ids = rare_candidates(&conn, &clauses).unwrap().unwrap();
        ids.sort_unstable();
        assert_eq!(ids, expected);
        let lookup = clause_lookup(&conn, &clauses[0], 72, 18).unwrap().unwrap();
        let plan = conn.query_plan(
            &lookup.selects.join(" UNION ALL "),
            params_from_iter(lookup.params),
        );
        assert!(
            !plan
                .iter()
                .any(|step| step.contains("SCAN messages_content")),
            "{plan:?}"
        );
    }
}
