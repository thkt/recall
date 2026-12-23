use super::*;
use std::{
    io::pipe,
    os::{fd::OwnedFd, unix::net::UnixDatagram},
    process::Stdio,
};

fn snapshot(c: &Cli) -> (Vec<u8>, Vec<u8>) {
    (
        fs::read(&c.db).unwrap(),
        fs::read(c.db.with_extension("db-wal")).unwrap(),
    )
}

#[test]
fn reject_old_index() {
    let c = Cli::new();
    let live = c.root.path().join("live.db");
    {
        let writer = Connection::open(&live).unwrap();
        writer
            .pragma_update_and_check(None, "journal_mode", "WAL", |row| row.get::<_, String>(0))
            .unwrap();
        writer
            .execute("CREATE TABLE sessions(session_id TEXT PRIMARY KEY)", [])
            .unwrap();
        for ext in ["db", "db-wal"] {
            fs::copy(live.with_extension(ext), c.db.with_extension(ext)).unwrap();
        }
    }
    let before = snapshot(&c);
    for args in [
        &["status"][..],
        &["show", "x"],
        &["search", "x"],
        &["classify"],
        &["index"],
        &["rebuild"],
    ] {
        assert!(c.error(args, 65).contains("recall index --db-path"));
        assert_eq!(snapshot(&c), before);
    }
}

#[test]
fn invalid_indexes() {
    let c = Cli::new();
    let unhealthy = || assert_eq!(c.run(&["doctor"])["healthy"], false);
    fs::write(&c.db, "").unwrap();
    assert_eq!(c.run(&["status"])["sessions"], 0);
    assert!(c.search(&["needle"]).is_empty());
    assert!(
        c.error(&["show", "missing"], 64)
            .contains("Database not found")
    );
    unhealthy();
    fs::write(&c.db, "not a db".repeat(40)).unwrap();
    unhealthy();
    fs::remove_file(&c.db).unwrap();
    fs::write(c.log("item"), turn("user", "needle").to_string()).unwrap();
    c.run(&["index"]);
    let conn = c.connect();
    conn.execute("UPDATE embedding_identity SET fingerprint='mismatch'", [])
        .unwrap();
    unhealthy();
    assert_eq!(c.one(&["needle"])["session_id"], "item");
    c.run(&["status", "--verbose"]);
    let checkpoint = |sql| {
        conn.query_row(sql, [], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })
        .unwrap()
    };
    checkpoint("PRAGMA wal_checkpoint(TRUNCATE)");
    let before = fs::read(&c.db).unwrap();
    for command in ["index", "rebuild", "classify"] {
        c.error(&[command], 65);
        assert_eq!(checkpoint("PRAGMA wal_checkpoint(PASSIVE)"), (0, 0, 0));
        assert_eq!(fs::read(&c.db).unwrap(), before);
    }
    drop(conn);
    c.sql("ALTER TABLE embedding_identity RENAME COLUMN fingerprint TO missing");
    unhealthy();
    c.sql("DROP TABLE parse_diagnostics");
    c.error(&["status"], 65);
    unhealthy();
    c.sql("ALTER TABLE qa_chunks ADD COLUMN vec_rowid_lo INTEGER");
    for args in [
        &["index"][..],
        &["classify", "--dry-run"],
        &["status"],
        &["show", "test"],
        &["search", "query"],
    ] {
        assert!(c.error(args, 65).contains("earlier layout"));
    }
    unhealthy();
}

#[test]
fn stale() {
    let c = Cli::new();
    c.run(&["index"]);
    for ext in ["db-wal", "db-shm"] {
        let path = c.db.with_extension(ext);
        if path.exists() {
            fs::remove_file(path).unwrap();
        }
    }
    fs::write(c.db.with_extension("db-wal"), "uncheckpointed").unwrap();
    let before = snapshot(&c);
    let _restore = temporary_mode(c.root.path(), 0o555);
    assert!(
        envelope(&mut c.command(&["status"]))["notes"]
            .to_string()
            .contains("read-only")
    );
    for args in [["classify", "--dry-run"], ["show", "absent"]] {
        assert!(c.error(&args, 65).contains("read-only"));
    }
    assert_eq!(snapshot(&c), before);
}

#[test]
fn corrupt_rows() {
    let c = Cli::new();
    for (id, text) in [("unsafe\x07", "unsafe"), ("good", "fresh news")] {
        fs::write(c.log(id), turn("user", text).to_string()).unwrap();
    }
    c.run(&["index"]);
    let hit = c.one(&["unsafe"]);
    assert_eq!(hit["session_id"], "unsafe");
    assert_eq!(c.run(&inspect(&hit))["session_id"], "unsafe");
    c.sql("INSERT INTO messages VALUES(42,'user','needle'); INSERT INTO messages VALUES(NULL,'user','missing');");
    assert!(c.search(&["needle"]).is_empty());
    c.error(&["search", "missing", "--include-automated"], 65);
    c.sql("INSERT INTO session_files VALUES('good','/file'); UPDATE sessions SET file_path=x'ff'");
    assert!(c.search(&["fresh"]).is_empty());
    assert!(c.search(&["--file", "file"]).is_empty());
    c.sql("DROP TABLE session_files");
    assert!(
        c.error(&["search", "--file", "file"], 65)
            .contains("scanned-files")
    );
}

#[test]
fn missing_message_range_columns_leave_the_database_untouched() {
    let c = Cli::new();
    fs::write(c.log("good"), turn("user", "kept").to_string()).unwrap();
    let manifest = stage_model(&c);
    let command = |args: &[&str]| {
        let mut cmd = c.command(args);
        cmd.env("RECALL_MODEL_MANIFEST", &manifest)
            .env("RECALL_MODEL_DIR", c.root.path());
        cmd
    };
    envelope(&mut command(&["index"]));
    let writer = c.connect();
    writer.execute_batch("ALTER TABLE sessions DROP COLUMN message_rowid_lo; ALTER TABLE sessions DROP COLUMN message_rowid_hi;").unwrap();
    let before = snapshot(&c);
    for args in [&["doctor"][..], &["doctor", "--fix"]] {
        let report = envelope(&mut command(args));
        let check = &report["data"]["checks"][0];
        assert_eq!(check["name"], "schema");
        assert_eq!(check["ok"], false);
        assert_eq!(report["data"]["repaired"], Value::Null);
        assert!(snapshot(&c) == before, "{args:?}");
    }
    for args in [
        &["index"][..],
        &["rebuild"],
        &["classify"],
        &["classify", "--dry-run"],
        &["status"],
        &["search", "kept"],
        &["show", "good"],
    ] {
        assert!(
            string(&failure(&mut command(args), 65)["error"]["message"])
                .contains("recall index --db-path")
        );
        assert!(snapshot(&c) == before, "{args:?}");
    }
}

#[test]
fn manifest() {
    let c = Cli::new();
    let original = c.manifest(&[]);
    let spec = c.root.path().join("manifest");
    let path = spec.to_str().unwrap();
    for (key, value) in [
        ("model_id", json!("")),
        ("revision", json!("main")),
        ("tokenizer_revision", json!("main")),
        ("model_sha256", json!("0")),
        ("tokenizer_sha256", json!("A".repeat(64))),
        ("dimensions", json!(1024)),
        ("implementation", json!("bad")),
        ("pooling", json!("bad")),
        ("typo", json!(1)),
        ("model_url", json!("http://localhost")),
        ("tokenizer_url", json!("http://localhost")),
    ] {
        let mut invalid = original.clone();
        invalid[key] = value;
        fs::write(path, invalid.to_string()).unwrap();
        assert!(
            c.error(&["index", "--model-manifest", path], 65)
                .contains("invalid model manifest"),
            "{key}"
        );
        assert!(!c.db.exists());
    }
    fs::write(path, original.to_string()).unwrap();
    assert_eq!(c.manifest(&["--model-manifest", path]), original);
    let cache = c.root.path().join("missing");
    fs::create_dir_all(&cache).unwrap();
    let weights = cache.join("model.safetensors");
    fs::write(&weights, "not weights").unwrap();
    fs::write(cache.join("tokenizer.json"), "invalid").unwrap();
    let mut unreachable = original;
    unreachable["model_url"] = json!("https://127.0.0.1:9/model.safetensors");
    fs::write(path, unreachable.to_string()).unwrap();
    c.error(&["--model-manifest", path, "model", "download"], 75);
    assert_eq!(fs::read(weights).unwrap(), b"not weights");
    assert!(c.raw(&["--help"]).0.contains("Usage:"));
    for args in [
        &["model", "serve"][..],
        &["index", "--token-budget", "2048"],
        &["rebuild", "--forward-pause-ms", "700"],
    ] {
        assert!(c.error(args, 64).contains(args[1]));
    }
    c.error(&[], 64);
    c.error(&["--json", "status"], 64);
    c.error(&["search"], 64);
    assert!(c.raw(&["--version"]).0.contains(env!("CARGO_PKG_VERSION")));
    let xdg = c.root.path().join("xdg");
    for base in [None, Some(""), Some("relative"), xdg.to_str()] {
        let mut cmd = c.command(&["index"]);
        cmd.env_remove("RECALL_DB")
            .env_remove("RECALL_CLAUDE_DIR")
            .env_remove("RECALL_CODEX_DIR");
        if let Some(value) = base {
            cmd.env("XDG_DATA_HOME", value);
        }
        envelope(&mut cmd);
        let location = if base == xdg.to_str() {
            xdg.clone()
        } else {
            c.root.path().join(".local/share")
        };
        let files: Vec<_> = fs::read_dir(location.join("recall/indexes"))
            .unwrap()
            .map(|dir| dir.unwrap().path().join("recall.db"))
            .filter(|p| p.exists())
            .collect();
        assert_eq!(files.len(), 1);
        fs::remove_file(&files[0]).unwrap();
    }
}

#[test]
fn streams() {
    let c = Cli::new();
    let (reader, writer) = pipe().unwrap();
    drop(reader);
    let invalid = OwnedFd::from(UnixDatagram::unbound().unwrap());
    for (dest, code) in [(Stdio::from(writer), 0), (Stdio::from(invalid), 74)] {
        let (_, err) = output(c.command(&["model", "manifest"]).stdout(dest), code);
        if code == 0 {
            assert!(err.is_empty());
        } else {
            let report: Value = serde_json::from_str(&err).unwrap();
            assert_eq!(report["error"]["code"], "IO_ERROR");
            assert_eq!(report["error"]["retryable"], false);
        }
    }
}

#[test]
fn failures_keep_earlier_warnings_and_the_original_error() {
    let c = Cli::new();
    c.pairs("first", &[("original", "answer")]);
    c.run(&["index"]);
    let syntax = failure(
        &mut c.command(&["search", "x NOT", "--exclude-current"]),
        65,
    );
    assert!(
        syntax["notes"]
            .to_string()
            .contains("--exclude-current has no effect")
    );
    c.sql("CREATE TRIGGER stop BEFORE INSERT ON qa_chunks BEGIN SELECT RAISE(ABORT,'stop insert'); END");
    c.pairs("second", &[("another", "answer")]);
    for command in ["index", "rebuild"] {
        let report = failure(
            c.command(&[command]).env("RECALL_CODEX_DIR", "relative"),
            74,
        );
        assert!(string(&report["error"]["message"]).contains("stop insert"));
        assert!(
            report["notes"]
                .to_string()
                .contains("root could not be fully read")
        );
    }
}

#[test]
fn manifest_escapes_terminal_controls_without_changing_the_model() {
    let c = Cli::new();
    let mut model = c.manifest(&[]);
    model["model_id"] = json!("日本語\u{1b}[31m\u{7f}\u{9b}32m\\u009b");
    let path = c.root.path().join("custom.json");
    fs::write(&path, model.to_string()).unwrap();
    let args = ["--model-manifest", path.to_str().unwrap()];
    let (out, _) = c.raw(&[args[0], args[1], "model", "manifest"]);
    assert!(!out.trim_end_matches('\n').contains(char::is_control));
    fs::write(&path, out).unwrap();
    assert_eq!(c.manifest(&args), model);
}
