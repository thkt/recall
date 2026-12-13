use super::*;

#[test]
fn inspect_windows() {
    let c = Cli::new();
    let decision = format!(
        "{}結論は認証を OAuth に統一する。",
        "背景の説明。".repeat(180)
    );
    let long = "界".repeat(4001);
    let clean = ["plain", "red", "abc", &long, &decision];
    let mut file = fs::File::create(c.log("one")).unwrap();
    for text in [
        "plain",
        "\x1b[31mred\x1b[0m",
        "\x1b]0;hello\x07abc",
        &long,
        &decision,
    ] {
        writeln!(file, "{}", turn("user", text)).unwrap();
    }
    c.run(&["index"]);
    assert_eq!(texts(&c.run(&["show", "one"])), clean);
    assert_eq!(c.one(&["\"認証\""])["excerpt"], decision);
    let first = c.one(&["\"plain\""]);
    for (row, word) in ["plain", "red", "abc", "界", "認証"].iter().enumerate() {
        let found = c.one(&[&format!("\"{word}\"")]);
        for width in [0, 1, 3, 51] {
            let mut args = inspect(&found);
            let at = args.iter().position(|s| *s == "--window").unwrap() + 1;
            let arg = width.to_string();
            args[at] = &arg;
            args.push("--verbose");
            let shown = c.run(&args);
            assert_eq!(shown["window"], width.min(50));
            let expected: Vec<_> = clean
                .iter()
                .enumerate()
                .filter(|(i, _)| i.abs_diff(row) <= width)
                .map(|(i, text)| {
                    let text = if i != row && text.chars().count() > 4000 {
                        format!("{}…", text.chars().take(4000).collect::<String>())
                    } else {
                        (*text).to_owned()
                    };
                    json!({"role":"user","text":text,"rowid":i+1,"in_chunk":i==row})
                })
                .collect();
            assert_eq!(shown["messages"], json!(expected), "{word} {width}");
        }
    }
    c.sql("UPDATE qa_chunks SET src_rowid_lo=NULL WHERE id=1");
    c.error(&inspect(&first), 64);
    assert_eq!(c.one(&["\"plain\""])["inspect"], "recall show one");
    fs::write(c.log("one-more"), format!("{}\n", turn("user", &decision))).unwrap();
    c.run(&["index"]);
    for query in ["\"認証\"", "\"OAuth\"", "認証 AND OAuth"] {
        let hits = c.search(&[query]);
        assert_eq!(hits.len(), 2);
        let hit = hits.iter().find(|h| h["session_id"] == "one").unwrap();
        let excerpt = string(&hit["excerpt"]);
        assert!(excerpt.len() <= 512 && excerpt.contains("OAuth"));
        assert_eq!(texts(&c.run(&inspect(hit))), [decision.as_str()]);
    }
}

#[test]
fn inspect_references() {
    let c = Cli::new();
    let lunar = ("lunar", "moon");
    let solar = ("solar", "sun");
    c.pairs("alpha", &[lunar, solar]);
    c.run(&["index"]);
    let hit = c.one(&["\"solar\""]);
    let saved = inspect(&hit);
    let verify = saved.iter().position(|s| *s == "--verify").unwrap();
    c.error(&saved[..verify], 64);
    c.error(&["show", "alpha", "--verify", saved[verify + 1]], 64);
    c.error(&["show", "alpha", "--window", "0"], 64);
    c.pairs("alpha", &[("intro", "start"), lunar, solar]);
    c.run(&["index"]);
    assert_eq!(texts(&c.run(&saved)), ["solar", "sun"]);
    c.run(&["rebuild"]);
    assert!(c.error(&saved, 64).contains("search"));
    let answer = format!("{}最終決定は37秒。", "界".repeat(5500));
    let earlier = ("solar の検討を始めたときの仮の提案です。", "old");
    let write = |text: &str| {
        c.pairs(
            "alpha",
            &[lunar, earlier, ("solar", text), ("other", "end")],
        )
    };
    write(&answer);
    c.run(&["rebuild"]);
    let hit = c.one(&["\"solar\""]);
    let saved = inspect(&hit);
    for found in [&hit, &c.one(&["\"最終決定\""])] {
        assert_eq!(texts(&c.run(&inspect(found))), ["solar", answer.as_str()]);
    }
    let anchor = saved[saved.iter().position(|s| *s == "--chunk").unwrap() + 1]
        .parse::<i64>()
        .unwrap();
    let adjust = |delta: i64| {
        c.connect()
            .execute(
                "UPDATE qa_chunks SET src_rowid_hi=src_rowid_hi+? WHERE id=?",
                [delta, anchor],
            )
            .unwrap()
    };
    assert_eq!(adjust(1), 1);
    assert_eq!(inspect(&c.one(&["\"solar\""])), ["show", "alpha"]);
    assert_eq!(adjust(-1), 1);
    write(&format!("{answer}撤回"));
    c.run(&["index"]);
    c.error(&saved, 64);
    c.sql("UPDATE messages SET role=NULL WHERE text='moon'");
    let hit = c.one(&["\"lunar\""]);
    assert_eq!(hit["session_id"], "alpha");
    assert_eq!(hit["inspect"], "recall show alpha");
}

#[test]
fn preview() {
    let c = Cli::new();
    let path = c.log("human");
    let text = format!("  \t質問\n{}\x1b[1mbcd\x1b[0m", "あ".repeat(75));
    fs::write(&path, turn("user", &text).to_string()).unwrap();
    c.run(&["index"]);
    fs::remove_file(path).unwrap();
    assert_eq!(c.run(&["classify", "--all"])["classified"], 0);
    let conn = c.connect();
    conn.execute("UPDATE sessions SET session_type=NULL", [])
        .unwrap();
    let (out, err) = c.human(&["classify", "--dry-run"], 0);
    assert_eq!(
        out.lines().next().unwrap(),
        format!("human [interactive] 質問 {}bc", "あ".repeat(75))
    );
    assert!(err.contains("missing file"));
    let label: Option<String> = conn
        .query_row("SELECT session_type FROM sessions", [], |row| row.get(0))
        .unwrap();
    assert_eq!(label, None);
}
