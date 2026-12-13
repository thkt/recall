use super::*;

#[test]
fn check_queries() {
    let c = Cli::new();
    let terms = ["認証", "決済", "auth", "fee", "beta", "x"];
    let mut records = Vec::new();
    for n in 0..64 {
        let id = format!("case-{n:02}");
        let mut words: Vec<_> = terms
            .iter()
            .rev()
            .enumerate()
            .filter(|(i, _)| n & (1 << i) != 0)
            .map(|(_, term)| *term)
            .collect();
        words.sort_unstable();
        let text = if words.is_empty() {
            "unrelated".to_owned()
        } else {
            words.join(" ")
        };
        let mut message = turn("user", &text);
        message["cwd"] = json!(if n % 2 == 1 { "/app" } else { "/lib" });
        fs::write(c.log(&id), format!("{message}\n")).unwrap();
        records.push((id, words, text));
    }
    for (command, unchanged) in [("index", 0), ("index", 64), ("rebuild", 0)] {
        let counts = &c.run(&[command])["observations"]["counts"];
        assert_eq!(counts["sessions_stored"], 64);
        assert_eq!(counts["files_unchanged"], unchanged);
    }
    assert_eq!(c.run(&["status"])["sessions"], 64);
    assert_eq!(c.run(&["doctor"])["healthy"], true);
    for (id, _, text) in &records {
        assert_eq!(
            c.run(&["show", id])["messages"],
            json!([{"role":"user","text":text}])
        );
    }
    for a in terms {
        for b in terms {
            let check = |query: String, matches: fn(bool, bool, bool) -> bool| {
                let expected: Vec<_> = records
                    .iter()
                    .filter(|(_, words, _)| {
                        matches(
                            words.contains(&a),
                            words.contains(&b),
                            words.contains(&"fee"),
                        )
                    })
                    .map(|(id, _, _)| id.as_str())
                    .collect();
                assert_eq!(
                    ids(&c.search(&[&query, "--limit", "100"])),
                    expected,
                    "{query}"
                );
            };
            check(format!("{a} AND {b}"), |x, y, _| x && y);
            check(format!("{a} OR {b}"), |x, y, _| x || y);
            check(format!("{a} NOT {b}"), |x, y, _| x && !y);
            check(format!("({a} OR {b}) NOT fee"), |x, y, fee| {
                (x || y) && !fee
            });
        }
    }
    for q in ["", " ", "absent"] {
        assert!(c.search(&[q]).is_empty());
    }
    for args in [
        &["show", "case-"][..],
        &["show", "none"],
        &["search", "--limit", "0", "foo"],
        &["search"],
    ] {
        c.error(args, 64);
    }
    let partial = "auth beta absent";
    assert!(c.search(&[partial]).is_empty());
    let hits = c.search(&[partial, "--partial", "--limit", "100"]);
    assert_eq!(
        ids(&hits),
        ids(&c.search(&["auth AND beta", "--limit", "100"]))
    );
    let shown = c.run(&inspect(&hits[0]));
    assert_eq!(shown["session_id"], hits[0]["session_id"]);
    assert_eq!(shown["messages"][0]["in_chunk"], true);
    let ranked = c.search(&["auth"]);
    let hit = &ranked[0];
    let current = string(&hit["session_id"]);
    let mut args = inspect(hit);
    let shown = c.run(&args);
    assert_eq!(shown["session_id"], current);
    assert_eq!(shown["messages"][0]["in_chunk"], true);
    args[1] = if current == "case-00" {
        "case-01"
    } else {
        "case-00"
    };
    assert!(c.error(&args, 64).contains("belongs to session"));
    for flag in ["--exclude-current", "--only-current", "--include-current"] {
        let expected: Vec<_> = records
            .iter()
            .filter(|(id, words, _)| {
                words.contains(&"auth")
                    && match flag {
                        "--exclude-current" => id != current,
                        "--only-current" => id == current,
                        _ => true,
                    }
            })
            .map(|r| r.0.as_str())
            .collect();
        let reply = envelope(
            c.json(&["search", "auth", flag, "--limit", "100"])
                .env("CLAUDE_CODE_SESSION_ID", current),
        );
        assert_eq!(ids(reply["data"]["results"].as_array().unwrap()), expected);
    }
    let snapshot = || {
        (
            c.db.metadata().unwrap().modified().unwrap(),
            fs::read(&c.db).unwrap(),
        )
    };
    let before = snapshot();
    assert_eq!(
        c.run(&["classify", "--all", "--dry-run"])["interactive"],
        64
    );
    assert_eq!(snapshot(), before);
    for n in 1..ranked.len() {
        assert_eq!(c.search(&["auth", "--limit", &n.to_string()]), ranked[..n]);
    }
    assert_eq!(c.run(&["classify", "--all"])["interactive"], 64);
}

#[test]
fn query_edges() {
    let c = Cli::new();
    for (id, path, body) in [
        ("exact", "a_b.rs", "認証 A%"),
        ("suffix", "/app/a_b.rs", "再認証"),
        ("wildcard", "/app/axb.rs", "認証する"),
        ("system", "/app/auto.rs", "認証する"),
    ] {
        let record = json!({"type":"user","isSidechain":id=="system","timestamp":"2026-01-01T01:02:03Z","cwd":"/%app","message":{"content":[
            {"type":"tool_use","name":"Edit","input":{"file_path":path}},{"type":"text","text":body}
        ]}});
        fs::write(c.log(id), record.to_string()).unwrap();
    }
    c.run(&["index"]);
    for (args, expected) in [
        (&["--file", "a_b.rs"][..], &["exact", "suffix"][..]),
        (&["認証", "--file", "a_b.rs"], &["exact", "suffix"]),
        (
            &["認証", "--project", "/%", "--include-automated"],
            &["exact", "suffix", "system", "wildcard"],
        ),
        (&["\"再認証\""], &["suffix"]),
        (&["\"認証する\""], &["wildcard"]),
        (&["A%"], &["exact"]),
        (&["再認証 NOT 認証"], &[]),
        (
            &["認証", "--days", &i64::MAX.to_string()],
            &["exact", "suffix", "wildcard"],
        ),
        (
            &["認証", "--exclude-current"],
            &["exact", "suffix", "wildcard"],
        ),
    ] {
        assert_eq!(ids(&c.search(args)), expected, "{args:?}");
    }
    for q in [
        "NOT test",
        "test AND NOT other",
        "認証 NOT",
        &format!("{}abc OR def", "(".repeat(40)),
        &format!("alpha{}", " NOT beta".repeat(10000)),
    ] {
        c.error(&["search", q], 65);
    }
    c.error(&["search", "認証", "--only-current"], 64);
    for args in [
        &["search", "認証"][..],
        &["search", "--file", "a_b.rs"],
        &["show", "exact"],
        &["doctor"],
        &["status", "--verbose"],
    ] {
        assert!(!c.human(args, 0).0.trim().is_empty());
    }
    c.sql("UPDATE sessions SET source='unknown' WHERE session_id='suffix'");
    assert_eq!(c.run(&["show", "suffix"])["source"], "claude");
    assert_eq!(c.search(&["--file", "a_b.rs"]).len(), 1);
    let checked = |args: &[&str], incomplete: bool| {
        let mut response = envelope(&mut c.json(args));
        let notes = &response["notes"].to_string();
        assert_eq!(notes.contains("results may be incomplete"), incomplete);
        assert_eq!(response["degraded"], incomplete);
        assert!(!incomplete || notes.contains("recall doctor"));
        response["data"]["results"].take()
    };
    assert_eq!(
        checked(&["search", "\"認証\""], true)
            .as_array()
            .unwrap()
            .len(),
        2
    );
    c.sql("INSERT INTO messages(session_id,role,text) VALUES ('exact','user','needle'),('suffix','user','needle in a much longer message')");
    assert_eq!(
        checked(&["search", "\"needle\"", "--limit", "1"], false)[0]["session_id"],
        "exact"
    );
    fs::remove_file(c.log("suffix")).unwrap();
    assert_eq!(c.run(&["index"])["skipped_roots"], json!([]));
    assert!(!texts(&c.run(&["show", "suffix"])).is_empty());
    let other: i64 = c
        .connect()
        .query_row(
            "SELECT id FROM qa_chunks WHERE session_id='wildcard'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    for chunk in [other, 999] {
        c.error(
            &[
                "show",
                "exact",
                "--chunk",
                &chunk.to_string(),
                "--verify",
                "wrong",
            ],
            64,
        );
    }
    let _db = temporary_mode(&c.db, 0o444);
    let _dir = temporary_mode(c.root.path(), 0o555);
    assert_eq!(c.run(&["status"])["sessions"], 4);
}

#[test]
fn question_scope() {
    let c = Cli::new();
    let answer = format!("{}42日で確定", "前".repeat(2000));
    c.pairs("target", &[("別件", "確定"), ("Orion 設定", &answer)]);
    c.pairs("other", &[("Orion 設定", "保留"), ("別件", "確定")]);
    c.pairs("self", &[("Orion 設定 確定", "保留")]);
    c.pairs("wild", &[("A% plan", "確定")]);
    c.pairs("near", &[("AB plan", "確定")]);
    c.run(&["index"]);
    for key in ["orion", "設定", "Orion 設定"] {
        let hit = c.one(&["確定", "--question", key, "--limit", "1"]);
        assert_eq!(hit["session_id"], "target");
        assert_eq!(texts(&c.run(&inspect(&hit))), ["Orion 設定", &answer]);
    }
    for q in ["確定", "(missing AND no) OR 確定"] {
        assert_eq!(c.one(&[q, "--question", "A%"])["session_id"], "wild");
    }
    let hit = c.one(&["日で確定", "--question", "Orion"]);
    assert_eq!(hit["session_id"], "target");
    let query = |count| format!("{}(日で確定 AND 42)", "(missing AND 仮) OR ".repeat(count));
    for count in [1, 500, 1000] {
        let reply = c.one(&[&query(count), "--question", "Orion"]);
        assert_eq!(reply["session_id"], "target");
        assert!(string(&reply["excerpt"]).contains("42日で確定"));
        assert_eq!(reply["inspect"], hit["inspect"]);
    }
    let mixed = format!("仮 OR {}", query(1000));
    for scoped in [false, true] {
        let search = |q: &str| {
            if scoped {
                c.one(&[q, "--question", "Orion"])
            } else {
                c.one(&[q])
            }
        };
        let expected = search("仮 OR (日で確定 AND 42)");
        assert_eq!(expected["session_id"], "target");
        assert_eq!(search(&mixed), expected);
    }
    assert!(c.search(&["確定 NOT 42", "--question", "Orion"]).is_empty());
    assert!(c.search(&["確定", "--question", "absent"]).is_empty());
    c.error(&["search", "確定", "--question", " "], 64);
    c.error(&["search", "--file", "a", "--question", "Orion"], 64);
    c.sql("CREATE TRIGGER stop_chunks BEFORE INSERT ON qa_chunks BEGIN SELECT RAISE(ABORT, 'stop'); END");
    let turns = [
        ("user", "Nova"),
        ("assistant", "検討中"),
        ("assistant", "承認済"),
        ("user", "別件"),
        ("assistant", "延期"),
    ];
    let mut log = fs::File::create(c.log("pending")).unwrap();
    for (role, text) in turns {
        writeln!(log, "{}", turn(role, text)).unwrap();
    }
    c.human(&["index"], 74);
    let check = |len| {
        let hit = c.one(&["承認済", "--question", "Nova"]);
        assert_eq!(hit["session_id"], "pending");
        assert!(c.search(&["延期", "--question", "Nova"]).is_empty());
        assert_eq!(
            texts(&c.run(&inspect(&hit))),
            turns[..len].iter().map(|t| t.1).collect::<Vec<_>>()
        );
    };
    check(5);
    c.sql("DROP TRIGGER stop_chunks");
    c.run(&["index"]);
    check(3);
    c.sql(
        "INSERT INTO messages(session_id, role, text) VALUES
    ('target','user','Atlas'),('other','assistant','approved'),('target','assistant','approved'),
    ('other','user','Atlas approved'),('other','user','別件'),('other','assistant','approved')",
    );
    for q in ["approved", "ap", "(approved AND ok) OR ap"] {
        assert_eq!(c.one(&[q, "--question", "Atlas"])["session_id"], "target");
    }
}

#[test]
fn turn_search_requires_both_sides_of_one_exchange_in_any_word_order() {
    let c = Cli::new();
    c.pairs(
        "target",
        &[("別件", "保留"), ("カシオ 本番", "ログは19日で確定")],
    );
    c.pairs(
        "other",
        &[("カシオ 本番", "保留"), ("別件", "ログは19日で確定")],
    );
    c.pairs("self", &[("カシオ 本番 ログ", "保留")]);
    c.pairs("reply", &[("別件", "カシオ 本番 ログ")]);
    c.run(&["index"]);
    for q in ["カシオ 本番 ログ", "ログ カシオ 本番", "本番 ログ"] {
        let hit = c.one(&[q, "--turn"]);
        assert_eq!(hit["session_id"], "target");
        assert_eq!(
            texts(&c.run(&inspect(&hit))),
            ["カシオ 本番", "ログは19日で確定"]
        );
    }
    assert!(
        c.search(&["カシオ 本番 ログ", "--turn", "--project", "/absent"])
            .is_empty()
    );
    assert!(c.search(&["カシオ 確定 欠落", "--turn"]).is_empty());
    c.sql(
        "INSERT INTO messages(session_id, role, text) VALUES
        ('target','user','Atlas'),('other','assistant','approved'),
        ('target','assistant','budget'),('target','assistant','approved'),
        ('other','user','Atlas'),('other','user','next'),('other','assistant','approved')",
    );
    assert!(c.search(&["Atlas budget approved", "--turn"]).is_empty());
    let hit = c.one(&["approved atlas", "--turn"]);
    assert_eq!(hit["session_id"], "target");
    assert!(string(&hit["excerpt"]).contains("approved"));
    for args in [
        vec!["search", "--turn", ""],
        vec!["search", "--turn", "alpha ALPHA"],
        vec!["search", "--turn", "alpha AND beta"],
        vec!["search", "--turn", "NEAR(欠落 条件) カシオ ログ"],
        vec!["search", "--turn", "カシオ near/3 ログ"],
        vec!["search", "--turn", "\"alpha\" beta"],
        vec!["search", "--turn", "alpha beta", "--partial"],
        vec!["search", "--turn", "alpha beta", "--question", "alpha"],
        vec!["search", "--turn", "--file", "a"],
    ] {
        c.error(&args, 64);
    }
}
