use super::*;

#[test]
fn excerpt_prefers_a_unique_range_then_a_snippet_and_ignores_chunks_without_a_range() {
    let (_dir, conn) = setup_test_db();
    let message = "authentication middleware configuration";
    let snippet = "**authentication** **middlew**...";
    let mut expected = Vec::new();
    let mut first_fragment = None;
    for (sid, ranges, excerpt) in [
        ("empty", 0, snippet),
        ("range-overlap", 2, snippet),
        ("ranged", 1, "ranged answer"),
        ("unranged", 0, snippet),
        ("unreadable-range", 1, snippet),
    ] {
        let row = insert_user_session(&conn, sid, NOW_MS, message);
        let id = 10 * row;
        if ranges > 1 {
            first_fragment = Some(id);
        }
        for i in 0..ranges {
            insert_chunk_over(&conn, id + i, sid, "ranged answer", row, row);
        }
        if sid != "empty" {
            let unranged = format!("{message} — unranged answer");
            insert_chunk(&conn, id + ranges, sid, &unranged);
        }
        if sid == "unreadable-range" {
            conn.run(
                "UPDATE qa_chunks SET content = CAST(content || X'FF' AS BLOB) WHERE id = ?",
                [id],
            );
        }
        expected.push((sid, excerpt, (sid == "ranged").then_some(id)));
    }
    let (results, warnings) =
        capture_warnings(|| search(&conn, "authentication middleware", &at_now()).unwrap());
    assert_eq!(sorted(found(&results)), expected);
    let split = results
        .iter()
        .find(|h| h.session.session_id == "range-overlap")
        .unwrap();
    assert_eq!(split.turn.as_ref().map(|t| t.0), first_fragment);
    let failures: Vec<_> = warnings
        .lines()
        .filter(|line| line.contains("snippet extraction failed"))
        .collect();
    assert_eq!(failures.len(), 1, "{warnings}");
    assert!(
        failures[0].contains("unreadable-range") && failures[0].contains("name: content"),
        "{warnings}"
    );
}

#[test]
fn chunks_and_snippets_follow_the_same_best_text_hit_even_with_vector_hits() {
    let (_dir, conn) = setup_test_db();
    let sessions = ["ranged-a", "ranged-b", "unranged", "snippet"];
    for sid in sessions {
        insert_session(&conn, sid, "claude", "/proj", NOW_MS);
    }
    for text in [
        "authentication earliest padded with many extra filler words to lower its rank",
        "authentication alpha",
        "authentication gamma",
    ] {
        for sid in sessions {
            let row = conn.seed_message(sid, "user", text);
            let body = format!("{text} — {sid}");
            match sid {
                "unranged" => insert_chunk(&conn, row, sid, &body),
                "snippet" => {}
                _ => insert_chunk_over(&conn, row, sid, &body, row, row),
            }
        }
    }
    insert_user_session(&conn, "other", NOW_MS, "authentication other session");
    insert_chunk(&conn, 99, "snippet", "authentication");
    insert_chunk_over(&conn, 100, "other", "belongs to another session", 5, 6);
    for results in [
        search(&conn, "authentication", &at_now()).unwrap(),
        hybrid_search(&conn, "authentication").results,
    ] {
        assert_eq!(
            sorted(found(&results)),
            [
                ("other", "**authentication** other s...", None),
                ("ranged-a", "authentication alpha — ranged-a", Some(5)),
                ("ranged-b", "authentication alpha — ranged-b", Some(6)),
                ("snippet", "**authentication** alpha", None),
                ("unranged", "**authentication** alpha", None),
            ]
        );
    }
}

#[test]
fn indexed_question_and_reply_share_a_chunk_even_when_another_turn_contains_the_matched_text() {
    let (_dir, mut conn) = db_with_messages(&[("s", "yes")]);
    for (role, text) in [
        ("assistant", "a quasar outshines its galaxy"),
        ("user", "did it say yes or no"),
        ("assistant", "the other answer"),
    ] {
        conn.seed_message("s", role, text);
    }
    index_chunks(&mut conn).unwrap();
    for (query, body, id) in [
        ("yes", "yes\na quasar outshines its galaxy", 1),
        ("quasar", "yes\na quasar outshines its galaxy", 1),
        ("other", "did it say yes or no\nthe other answer", 2),
    ] {
        let results = search(&conn, query, &at_now()).unwrap();
        assert_eq!(found(&results), [("s", body, Some(id))], "{query}");
    }
}

#[test]
fn an_unreadable_fts_snippet_falls_back_to_a_readable_vector_chunk_or_an_empty_excerpt() {
    let (_dir, conn) = setup_test_db();
    insert_session(&conn, "s", "claude", "/proj", NOW_MS);
    conn.batch("INSERT INTO messages(session_id,role,text) VALUES ('s','user',CAST(x'ff' AS TEXT) || ' needle')");
    insert_chunk(&conn, 7, "s", "nearest chunk");
    let (text, warnings) = capture_warnings(|| search(&conn, "needle", &at_now()).unwrap());
    assert!(warnings.contains("snippet extraction failed"), "{warnings}");
    assert_eq!(found(&text), [("s", "", None)]);
    let hybrid = || hybrid_search(&conn, "needle");
    assert_eq!(found(&hybrid().results), [("s", "nearest chunk", Some(7))]);
    conn.batch("UPDATE qa_chunks SET content = '' WHERE id = 7");
    assert_eq!(found(&hybrid().results), [("s", "", Some(7))]);
    conn.batch("UPDATE qa_chunks SET content = x'ff' WHERE id = 7");
    let unreadable = hybrid();
    assert_eq!(found(&unreadable.results), [("s", "", None)]);
    assert!(!unreadable.results_incomplete && !unreadable.vec_degraded);
}

#[test]
fn long_filtered_messages_show_a_compact_match() {
    for (left, right) in [(0, 3000), (3000, 3000), (3000, 0)] {
        let text = format!("{}Rust 設定 A%{}", "猫".repeat(left), "犬".repeat(right));
        let (_dir, mut conn) = db_with_messages(&[("long", &text)]);
        for indexed in [false, true] {
            if indexed {
                index_chunks(&mut conn).unwrap();
            }
            for query in ["設定", "rust AND 設定", "a%", "不在 OR 設定"] {
                let results = search(&conn, query, &at_now()).unwrap();
                let [hit] = results.as_slice() else {
                    panic!("{query}")
                };
                assert!(
                    hit.excerpt.len() <= 512,
                    "{query}: {} bytes",
                    hit.excerpt.len()
                );
                assert!(hit.excerpt.contains("Rust 設定 A%"));
                assert_eq!(hit.chunk_id, None);
            }
        }
    }
}

#[test]
fn filtered_excerpts_keep_the_original_case_of_unicode_fts_matches() {
    for (body, query) in [
        ("ПРИВЕТ", "привет NOT zz"),
        ("ÄÖÜX", "zz OR äöüx"),
        ("ＡＢＣ", "ａｂｃ NOT zz"),
        ("ΣΟΣ", "σος NOT zz"),
    ] {
        let text = format!("{} {body} {}", "猫".repeat(3000), "犬".repeat(3000));
        let (_dir, mut conn) = db_with_messages(&[("case", &text)]);
        index_chunks(&mut conn).unwrap();
        let results = search(&conn, query, &at_now()).unwrap();
        let [hit] = results.as_slice() else {
            panic!("{query}")
        };
        assert!(hit.excerpt.contains(body), "{query}");
        assert!(hit.excerpt.len() <= 512);
    }
}

#[test]
fn filtered_excerpts_follow_a_satisfied_branch_and_include_long_phrases() {
    let phrase = format!("{}ENDMARKER", "x".repeat(2500));
    for (text, query, expected) in [
        (
            format!(
                "alpha {} ПРИВЕТ zeta {}",
                "あ".repeat(2000),
                "い".repeat(2000)
            ),
            "(((alpha AND beta) OR привет) AND ((delta AND epsilon) OR zeta)) NOT zz".to_owned(),
            "ПРИВЕТ",
        ),
        (
            format!("設定 設定 {} RuSt {}", "あ".repeat(2000), "い".repeat(2000)),
            "設定 AND ru".to_owned(),
            "RuSt",
        ),
        (
            format!("alpha {} 結論", "あ".repeat(2000)),
            "(alpha AND 不在) OR 結論".to_owned(),
            "結論",
        ),
        (
            format!("alpha {} 結論 important", "あ".repeat(2000)),
            "((alpha AND 不在) OR 結論) AND important".to_owned(),
            "結論",
        ),
        (
            format!("alpha {} 結論", "あ".repeat(2000)),
            "((alpha AND 不在) OR 結論) NOT other".to_owned(),
            "結論",
        ),
        (
            format!("alpha {} ПРИВЕТ", "あ".repeat(2000)),
            "(alpha AND 不在) OR привет".to_owned(),
            "ПРИВЕТ",
        ),
        (
            format!("{}{}{}", "a".repeat(5000), phrase, "b".repeat(5000)),
            format!(r#""{phrase}" NOT xy"#),
            phrase.as_str(),
        ),
    ] {
        let (_dir, conn) = db_with_messages(&[("long", &text)]);
        let results = search(&conn, &query, &at_now()).unwrap();
        let [hit] = results.as_slice() else { panic!() };
        assert!(
            hit.excerpt.contains(expected),
            "missing match of {} bytes",
            expected.len()
        );
        assert!(hit.excerpt.len() <= 4096);
    }
}

#[test]
fn an_unmatched_short_alternative_preserves_fts_highlighting() {
    let long = format!("{} alpha beta {}", "猫".repeat(2000), "犬".repeat(2000));
    let (_dir, conn) = db_with_messages(&[("short", "alpha beta"), ("long", &long)]);
    let baseline = search(&conn, "alpha AND beta", &at_now()).unwrap();
    assert_eq!(baseline.len(), 2);
    for query in ["(alpha AND beta) OR 結論", "結論 OR (alpha AND beta)"] {
        let hits = search(&conn, query, &at_now()).unwrap();
        assert_eq!(hits.len(), baseline.len());
        for hit in hits {
            let original = baseline
                .iter()
                .find(|r| r.session.session_id == hit.session.session_id)
                .unwrap();
            assert_eq!(hit.excerpt, original.excerpt);
        }
    }
}

#[test]
fn semantic_previews_keep_both_ends_and_the_inspection_anchor() {
    let (_dir, conn) = db_with_messages(&[("s", "bread")]);
    insert_chunk(&conn, 7, "s", "authentication");
    let body = format!("質問{}結論", "🐈".repeat(800));
    conn.run("UPDATE qa_chunks SET content = ? WHERE id = 7", [&body]);
    let hits = hybrid_search(&conn, "authentication").results;
    let [hit] = hits.as_slice() else { panic!() };
    assert_eq!(hit.chunk_id, Some(7));
    assert!(hit.excerpt.len() <= 512);
    assert!(hit.excerpt.starts_with("質問") && hit.excerpt.ends_with("結論"));
}

#[test]
fn long_replies_keep_the_question_and_conclusion_when_the_question_matches() {
    let (_dir, mut conn) = db_with_messages(&[("s", "OAuth 認証は？"), ("other", "OAuth 認証")]);
    let reply = format!("採用理由 {} 採用決定", "📚".repeat(650));
    conn.seed_message("s", "assistant", &reply);
    index_chunks(&mut conn).unwrap();
    for query in ["OAuth", "認証"] {
        let hits = search(&conn, query, &at_now()).unwrap();
        assert_eq!(hits.len(), 2);
        let hit = hits.iter().find(|h| h.session.session_id == "s").unwrap();
        assert!(hit.excerpt.len() <= 512 && hit.chunk_id.is_some());
        assert!(
            hit.excerpt.contains("OAuth 認証は？") && hit.excerpt.contains("採用決定"),
            "{query}"
        );
    }
}

#[test]
fn compact_previews_keep_the_specific_match_despite_a_repeated_heading() {
    let answer = "タイムアウトは42秒、上限は7回";
    let (_dir, mut conn) = db_with_messages(&[("s", "タイムアウトと上限は？"), ("other", answer)]);
    let reply = format!(
        "タイムアウトの説明。{}{}{}",
        "前".repeat(400),
        answer,
        "後".repeat(400)
    );
    conn.seed_message("s", "assistant", &reply);
    index_chunks(&mut conn).unwrap();
    for query in ["42 AND タイムアウト", "タイムアウト AND 42", "上限 AND 7回"] {
        let hits = search(&conn, query, &at_now()).unwrap();
        assert_eq!(hits.len(), 2);
        let hit = hits.iter().find(|h| h.session.session_id == "s").unwrap();
        assert!(hit.chunk_id.is_some() && hit.excerpt.len() <= 512);
        assert!(hit.excerpt.contains(answer), "{query}");
    }
}

#[test]
fn identical_previews_show_where_the_replies_differ() {
    let (_dir, mut conn) = db_with_messages(&[("a", "OAuth 認証は？"), ("b", "OAuth 認証は？")]);
    let choices = [("a", "🔵 Blue"), ("b", "🔴 Red")];
    for (id, choice) in choices {
        let reply = format!(
            "{}{}{}共通の注意事項",
            "前".repeat(200),
            choice,
            "後".repeat(600)
        );
        conn.seed_message(id, "assistant", &reply);
    }
    index_chunks(&mut conn).unwrap();
    for query in ["OAuth", "認証"] {
        let hits = search(&conn, query, &at_now()).unwrap();
        assert_eq!(hits.len(), 2);
        for (id, choice) in choices {
            let hit = hits.iter().find(|h| h.session.session_id == id).unwrap();
            assert!(hit.excerpt.contains("OAuth 認証は？"));
            assert!(hit.excerpt.contains(choice), "{id}: {}", hit.excerpt);
            assert!(hit.excerpt.ends_with("共通の注意事項"));
            assert!(hit.excerpt.len() <= 512 && hit.chunk_id.is_some());
        }
    }
}

#[test]
fn a_long_reply_keeps_its_own_match_and_reference_when_the_question_repeats_the_term() {
    let (_dir, mut conn) =
        db_with_messages(&[("s", "設定の変更は？"), ("other", "設定の変更は？")]);
    let reply = format!("{}設定は維持する。{}", "前".repeat(300), "後".repeat(300));
    conn.seed_message("s", "assistant", &reply);
    conn.seed_message("other", "assistant", "別の設定");
    index_chunks(&mut conn).unwrap();
    let opts = SearchOptions {
        question: Some("設定の変更".into()),
        ..at_now()
    };
    let results = search(&conn, "設定", &opts).unwrap();
    assert_eq!(results.len(), 2);
    let hit = results
        .iter()
        .find(|h| h.session.session_id == "s")
        .unwrap();
    assert!(hit.excerpt.contains("設定は維持する。"));
    assert!(hit.excerpt.len() <= 512);
    assert!(hit.chunk_id.is_some());
    assert_eq!(hit.turn.as_ref().map(|turn| turn.0), hit.chunk_id);
}
