use super::*;
use std::os::unix::fs::symlink;

fn item(role: &str, text: &str) -> Value {
    json!({"type":"response_item","payload":{"role":role,"content":text}})
}

#[test]
fn lifecycle() {
    let c = Cli::new();
    for args in [&["status"][..], &["doctor"], &["search", "missing"]] {
        let report = envelope(&mut c.command(args));
        assert_eq!(report["degraded"], true);
        assert!(report["notes"].to_string().contains("recall index"));
        if args[0] == "search" {
            assert_eq!(report["data"]["results"], json!([]));
        }
    }
    assert!(
        c.error(&["show", "missing"], 64)
            .contains("Database not found")
    );
    assert_eq!(c.run(&["classify", "--dry-run"])["classified"], 0);
    assert!(!c.db.exists());
    assert_eq!(
        c.run(&["index"])["observations"]["counts"]["sessions_stored"],
        0
    );
    let rollout = c.codex.join("rollout-2026-01-01.jsonl");
    let meta = json!({"type":"session_meta","timestamp":"2026-01-01T01:02:03Z","payload":{"id":"remote","cwd":"/prod"}});
    let text = format!(
        "{meta}\n{}\n{}\n",
        item("user", "what is \x1b[31mred\x1b[0m?"),
        item("assistant", "secret-red fox")
    );
    fs::write(&rollout, [text.as_bytes(), b"secret-bad\n\xff\n{"].concat()).unwrap();
    for command in ["index", "index", "rebuild"] {
        let report = c.run(&[command]);
        let [issue] = report["parse_diagnostics"].as_array().unwrap().as_slice() else {
            panic!("{report}")
        };
        for key in [
            "invalid_json_lines",
            "invalid_utf8_lines",
            "incomplete_tail_lines",
        ] {
            assert_eq!(issue[key], 1);
        }
    }
    assert_eq!(texts(&c.run(&["show", "remote"]))[0], "what is red?");
    assert_eq!(c.run(&["classify", "--all"])["classified"], 0);
    fs::write(&rollout, text).unwrap();
    assert_eq!(c.run(&["index"])["parse_diagnostics"], json!([]));
    assert!(c.search(&["red", "--source", "claude"]).is_empty());
    assert_eq!(
        c.one(&["red", "--project", "/prod", "--source", "codex"])["session_id"],
        "remote"
    );
    {
        let _restore = temporary_mode(&rollout, 0);
        assert_eq!(
            c.run(&["rebuild"])["parse_diagnostics"][0]["read_error"],
            true
        );
    }
    assert_eq!(c.run(&["index"])["parse_diagnostics"], json!([]));
    let moved = c.root.path().join("moved");
    fs::rename(&c.codex, &moved).unwrap();
    assert_eq!(c.run(&["status"])["sessions"], 1);
    assert!(
        !c.run(&["index"])["skipped_roots"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    fs::rename(moved, &c.codex).unwrap();
    fs::remove_file(rollout).unwrap();
    assert_eq!(
        c.run(&["index"])["observations"]["counts"]["sessions_stored"],
        0
    );
}

#[test]
fn chunk_failure_recovery() {
    let c = Cli::new();
    let mut log = fs::File::create(c.codex.join("rollout-2026-01-01.jsonl")).unwrap();
    writeln!(
        log,
        "{}\n{}",
        json!({"type":"session_meta","payload":{"id":"existing"}}),
        item("user", "original")
    )
    .unwrap();
    c.run(&["index"]);
    writeln!(log, "{}", item("assistant", "correction")).unwrap();
    fs::write(c.log("new"), format!("{}\n", turn("user", "unrelated"))).unwrap();
    c.sql("CREATE TRIGGER stop_edit BEFORE INSERT ON qa_chunks WHEN NEW.session_id='existing' BEGIN SELECT RAISE(ABORT, 'stop edit'); END");
    for command in ["index", "rebuild"] {
        assert!(c.error(&[command], 74).contains("stop edit"));
        assert_eq!(ids(&c.search(&["original"])), ["existing"]);
        for (query, id) in [("correction", "existing"), ("unrelated", "new")] {
            let expected: Vec<_> = (command == "rebuild").then_some(id).into_iter().collect();
            assert_eq!(ids(&c.search(&[query])), expected, "{command} {query}");
        }
    }
    c.sql("DROP TRIGGER stop_edit");
    c.run(&["index"]);
    let hit = c.one(&["correction", "--question", "original"]);
    assert!(inspect(&hit).contains(&"--verify"));
    assert_eq!(ids(&c.search(&["unrelated"])), ["new"]);
}

#[test]
fn scan_changes() {
    let c = Cli::new();
    let parent = "01234567-89ab-cdef-0123-456789abcdef";
    let agent = c.claude.join(parent).join("subagents/agent-one.jsonl");
    fs::create_dir_all(agent.parent().unwrap()).unwrap();
    let mut message = turn("user", "guarded search");
    message["sessionId"] = json!(parent);
    fs::write(&agent, message.to_string()).unwrap();
    symlink(agent, c.log("alias")).unwrap();
    fs::write(c.log("empty"), "").unwrap();
    fs::write(c.log("ignored"), "{\"type\":\"progress\"}\n").unwrap();
    let date = c.codex.join("sessions/2026/02/02");
    fs::create_dir_all(&date).unwrap();
    let sources = [
        (json!("vscode"), false),
        (json!({"internal":"guardian"}), true),
        (json!({"subagent":"review"}), true),
        (json!({"subagent":{"other":"guardian"}}), true),
        (
            json!({"subagent":{"thread_spawn":{"parent_thread_id":parent,"depth":1}}}),
            true,
        ),
        (json!({"subagent":{"other":"future"}}), false),
        (json!({"subagent":{}}), false),
        (json!({"internal":"unknown"}), false),
    ];
    let rollout = |i| date.join(format!("rollout-{parent}-{i}.jsonl"));
    let write = |path: &Path, id: &str, source: &Value| {
        let meta = json!({"type":"session_meta","payload":{"id":id,"source":source}});
        fs::write(
            path,
            format!("{meta}\n{}\n", item("user", "guarded search")),
        )
        .unwrap();
    };
    for (i, (source, _)) in sources.iter().enumerate() {
        write(&rollout(i), &format!("case-{i}"), source);
    }
    envelope(
        c.command(&["index", "--verbose"])
            .env("RUST_LOG", "recall::indexer=debug"),
    );
    assert_eq!(c.run(&["status"])["sessions"], sources.len() + 1);
    assert_eq!(
        c.run(&["classify", "--all"])["automated"],
        1 + sources.iter().filter(|s| s.1).count()
    );
    let label = |id: &str| {
        c.connect()
            .query_row(
                "SELECT session_type FROM sessions WHERE session_id=?",
                [id],
                |row| row.get::<_, String>(0),
            )
            .unwrap()
    };
    assert_eq!(label("agent-one"), "automated");
    let mut expected = Vec::new();
    for (i, (_, automated)) in sources.iter().enumerate() {
        let id = format!("case-{i}");
        assert_eq!(
            label(&id),
            if *automated {
                "automated"
            } else {
                "interactive"
            }
        );
        if !automated {
            expected.push(id);
        }
    }
    assert_eq!(
        ids(c.run(&["guarded"])["results"].as_array().unwrap()),
        expected
    );
    assert!(
        c.search(&["guarded", "--include-automated"])
            .iter()
            .any(|hit| hit["session_id"] == "agent-one" && hit["parent_session_id"] == parent)
    );
    let skipped = |cmd: &mut Command| {
        assert!(
            !envelope(cmd)["data"]["skipped_roots"]
                .as_array()
                .unwrap()
                .is_empty()
        )
    };
    skipped(c.command(&["index"]).env("RECALL_CODEX_DIR", "relative"));
    let hidden = c.root.path().join("hidden");
    fs::rename(&c.codex, &hidden).unwrap();
    skipped(
        c.command(&["index"])
            .env("RECALL_CODEX_ARCHIVED_DIR", &c.claude),
    );
    fs::rename(hidden, &c.codex).unwrap();
    {
        let _restore = temporary_mode(&date, 0);
        skipped(&mut c.command(&["index"]));
        assert_eq!(c.run(&["status"])["sessions"], sources.len() + 1);
    }
    let edge = c.claude.join("d/".repeat(9));
    let deep = edge.join("d");
    fs::create_dir_all(&deep).unwrap();
    for (dir, id) in [(edge, "edge"), (deep, "deep")] {
        fs::write(
            dir.join(format!("{id}.jsonl")),
            turn("user", "boundary").to_string(),
        )
        .unwrap();
    }
    let skipped = &c.run(&["index"])["skipped_roots"];
    assert_eq!(skipped.as_array().unwrap().len(), 1);
    assert_eq!(skipped[0]["reason"], "incomplete_enumeration");
    assert_eq!(
        ids(c.run(&["boundary"])["results"].as_array().unwrap()),
        ["edge"]
    );
    let path = rollout(0);
    write(&path, "replacement", &json!({"internal":"other"}));
    c.run(&["index"]);
    let shown = || c.run(&["show", "replacement"]);
    assert_eq!(texts(&shown())[0], "guarded search");
    c.error(&["show", "case-0"], 64);
    for id in ["conflict", "replacement"] {
        fs::write(
            &path,
            json!({"type":"session_meta","payload":{"id":id}}).to_string(),
        )
        .unwrap();
        c.run(&["index"]);
        assert_eq!(texts(&shown()).is_empty(), id == "replacement");
    }
}

#[test]
fn same_size_and_mtime_hide_an_edit_until_rebuild() {
    let c = Cli::new();
    let log = c.log("sample");
    let write = |text| fs::write(&log, format!("{}\n", turn("user", text))).unwrap();
    write("alpha");
    c.run(&["index"]);
    let before = log.metadata().unwrap();
    write("omega");
    fs::File::options()
        .write(true)
        .open(&log)
        .unwrap()
        .set_modified(before.modified().unwrap())
        .unwrap();
    let after = log.metadata().unwrap();
    assert_eq!(after.len(), before.len());
    assert_eq!(after.modified().unwrap(), before.modified().unwrap());

    c.run(&["index"]);
    assert_eq!(texts(&c.run(&["show", "sample"])), ["alpha"]);
    c.run(&["rebuild"]);
    assert_eq!(texts(&c.run(&["show", "sample"])), ["omega"]);
}

#[test]
fn without_the_insert_trigger_different_chunks_can_share_id_and_generation() {
    let c = Cli::new();
    let replacements = || {
        let [
            (old_id, old_generation, old_text),
            (new_id, new_generation, new_text),
        ] = ["old", "new"].map(|text| {
            fs::write(c.log("sample"), format!("{}\n", turn("user", text))).unwrap();
            c.run(&["rebuild"]);
            c.connect()
                .query_one("SELECT id, generation, content FROM qa_chunks", [], |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                })
                .unwrap()
        });
        assert_eq!(old_id, new_id);
        assert_ne!(old_text, new_text);
        (old_generation, new_generation)
    };

    let (old, new) = replacements();
    assert!(old < new);
    c.sql("DROP TRIGGER qa_chunks_insert_generation");
    let (old, new) = replacements();
    assert_eq!(old, new);
}

#[test]
fn tokenizers_upgrade_keeps_the_previous_index_readable_and_separate() {
    for old in [
        "8b6fbf433947ac982b21fa551005208af240574ee48f26bf4f63ad1538180639",
        "bc31447bc2329503f7f52f511083234985e5f7c06fa61f8cb384298d9624b0ed",
    ] {
        let mut c = Cli::new();
        let indexes = c.root.path().join(".local/share/recall/indexes");
        c.db = indexes.join(old).join("recall.db");
        c.pairs("previous", &[("old question", "old answer")]);
        c.run(&["index"]);
        c.connect()
            .execute("UPDATE embedding_identity SET fingerprint = ?", [old])
            .unwrap();
        let before = fs::read(&c.db).unwrap();
        c.pairs("current", &[("new question", "new answer")]);
        envelope(c.command(&["index"]).env_remove("RECALL_DB"));
        let current = envelope(c.command(&["status"]).env_remove("RECALL_DB"));
        assert_eq!(current["data"]["sessions"], 2);
        assert_eq!(c.run(&["status"])["sessions"], 1);
        assert_eq!(c.one(&["question"])["session_id"], "previous");
        for command in ["index", "rebuild", "classify"] {
            assert!(c.error(&[command], 65).contains("identity mismatch"));
        }
        fs::write(c.root.path().join("archive.jsonl"), c.raw(&["export"]).0).unwrap();
        assert!(
            c.error(&["import", "archive.jsonl"], 65)
                .contains("identity mismatch")
        );
        let report = c.run(&["doctor", "--fix"]);
        assert_eq!(report["healthy"], false);
        assert_eq!(report["repaired"], Value::Null);
        assert_eq!(fs::read(&c.db).unwrap(), before);
    }
}

#[test]
fn codex_rollouts_with_an_extra_uuid_keep_both_conversations() {
    let c = Cli::new();
    let id = "01900000-0000-7000-8000-000000000001";
    let variant = format!("{id}_01900000-0000-7000-8000-000000000002");
    let path = |key: &str| {
        c.codex
            .join(format!("rollout-2026-04-27T00-00-00-{key}.jsonl"))
    };
    let body = |text| {
        let meta = json!({"type":"session_meta","payload":{"id":id}});
        format!("{meta}\n{}\n", item("user", text))
    };
    fs::write(path(&variant), body("sapphire")).unwrap();
    c.run(&["index"]);
    assert_eq!(c.one(&["sapphire"])["session_id"], variant);
    fs::write(path(id), body("emerald")).unwrap();
    let archive = c.root.path().join("archive");
    fs::create_dir(&archive).unwrap();
    let compressed = archive
        .join(path(&variant).file_name().unwrap())
        .with_added_extension("zst");
    for command in ["index", "index", "rebuild"] {
        envelope(
            c.command(&[command])
                .env("RECALL_CODEX_ARCHIVED_DIR", &archive),
        );
        assert_eq!(c.run(&["status"])["sessions"], 2);
        for (key, text) in [(id, "emerald"), (variant.as_str(), "sapphire")] {
            assert_eq!(c.one(&[text])["session_id"], key);
            assert_eq!(texts(&c.run(&["show", key])), [text]);
        }
        if !compressed.exists() {
            fs::write(
                &compressed,
                zstd::encode_all(body("sapphire").as_bytes(), 0).unwrap(),
            )
            .unwrap();
            fs::remove_file(path(&variant)).unwrap();
        }
    }
    assert_eq!(c.run(&["classify", "--all"])["classified"], 2);
}

#[test]
fn incremental_summary_counts_chunks_created_during_reconciliation() {
    let c = Cli::new();
    c.pairs("one", &[("first", "answer")]);
    c.run(&["index"]);
    c.pairs("one", &[("first", "answer"), ("second", "another answer")]);
    let counts = &c.run(&["index"])["observations"]["counts"];
    assert_eq!(
        counts["chunks_created_committed"].as_u64().unwrap()
            + counts["chunks_reconciled_created_committed"]
                .as_u64()
                .unwrap(),
        1
    );
    assert_eq!(c.run(&["status"])["qa_chunks"], 2);
}

#[test]
fn only_verbose_emits_stage_diagnostics() {
    let c = Cli::new();
    c.pairs("one", &[("first", "answer")]);
    for action in ["index", "rebuild"] {
        let (out, err) = c.raw(&[action]);
        assert!(err.is_empty(), "{err}");
        let report: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(
            report["data"]["observations"]["counts"]["sessions_stored"],
            1
        );
        assert_eq!(
            report["data"]["observations"]["counts"]["chunks_unattempted"],
            1
        );
        let (_, err) = c.raw(&[action, "--verbose"]);
        assert!(err.contains("index: embedding counts: ") && err.contains("index: observations: "));
    }
}

#[test]
fn indexing_to_a_pipe_keeps_the_json_envelope_with_or_without_the_flag() {
    let c = Cli::new();
    for command in ["index", "rebuild"] {
        for args in [vec![command], vec![command, "--json"]] {
            let (stdout, stderr) = c.raw(&args);
            assert_eq!(stdout.lines().count(), 1);
            assert!(stderr.is_empty(), "{stderr}");
            let out: Value = serde_json::from_str(&stdout).unwrap();
            assert_eq!(out["data"]["observations"]["counts"]["sessions_stored"], 0);
            assert_eq!(out["degraded"], true);
            assert!(!out["notes"].as_array().unwrap().is_empty());
        }
    }
}
