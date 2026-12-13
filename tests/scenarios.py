import json
import os
import socket
import sqlite3
import subprocess
import sys
from contextlib import closing
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

binary = Path(sys.argv[1]).resolve()


def invoke(
    *args, code=0, current=None, model=False, human=False, errors=False, variables=None, incomplete=None
):
    env = {
        "HOME": str(root),
        "RECALL_DB": str(db),
        "RECALL_MODEL_DIR": str(root / "missing"),
        "RECALL_CLAUDE_DIR": str(claude),
        "RECALL_CODEX_DIR": str(codex),
        "LLVM_PROFILE_FILE": os.getenv("LLVM_PROFILE_FILE"),
    }
    env.update(variables or {})
    env = {k: v for k, v in env.items() if v is not None}
    if model:
        env["RECALL_MODEL_DIR"] = os.environ["RECALL_TEST_MODEL_DIR"]
    if current is not None:
        env["CLAUDE_CODE_SESSION_ID"] = current
    flags = [] if human else ["--json"]
    result = subprocess.run(
        [binary, *flags, *args], text=True, capture_output=True, env=env, cwd=root, check=False
    )
    assert "secret-" not in result.stderr
    assert result.returncode == code, (args, code, result.stderr)
    if code:
        assert not result.stdout and result.stderr
        if not human and not (code == 64 and result.stderr.startswith("error:")):
            report = json.loads(result.stderr.splitlines()[-1])["error"]
            assert report["code"] == {64: "USAGE_ERROR", 65: "DATA_ERROR", 75: "TEMP_FAILURE"}[code]
            assert report["retryable"] == (code == 75)
            assert report["message"]
        return result.stderr
    if human:
        return result.stderr if errors else result.stdout
    envelope = json.loads(result.stdout)
    assert set(envelope) == {"degraded", "notes", "data"}
    warnings = [note for note in envelope["notes"] if "automated session(s) matching" not in note]
    assert envelope["degraded"] == bool(warnings), (args, envelope["notes"])
    if incomplete is not None:
        assert any("results may be incomplete" in note for note in warnings) == incomplete
        assert envelope["degraded"] == incomplete
        if incomplete:
            assert any("recall doctor" in note for note in warnings)
    if model:
        assert not envelope["degraded"], envelope["notes"]
    return envelope["data"]


def check_queries():
    terms = ["認証", "決済", "auth", "fee", "beta", "x"]
    records = {}
    for n, bits in enumerate(product([False, True], repeat=len(terms))):
        name = f"case-{n:02}"
        selected = {term for term, use in zip(terms, bits) if use}
        records[name] = selected
        text = " ".join(sorted(selected)) or "unrelated"
        turn = {"type": "user", "message": {"content": text}, "cwd": "/app" if n % 2 else "/lib"}
        (claude / (name + ".jsonl")).write_text(json.dumps(turn, ensure_ascii=False) + "\n")
    for command, unchanged in [("index", 0), ("index", 64), ("rebuild", 0)]:
        report = invoke(command)["observations"]["counts"]
        assert report["sessions_stored"] == len(records)
        assert report["files_unchanged"] == unchanged
    assert invoke("status")["sessions"] == len(records)
    assert invoke("doctor")["healthy"]
    for name, words in records.items():
        expected = " ".join(sorted(words)) or "unrelated"
        assert invoke("show", name)["messages"] == [{"role": "user", "text": expected}]
    for a, b in product(terms, repeat=2):
        for query, predicate in [
            (f"{a} AND {b}", lambda x, y: x and y),
            (f"{a} OR {b}", lambda x, y: x or y),
            (f"{a} NOT {b}", lambda x, y: x and not y),
            (f"({a} OR {b}) NOT fee", lambda x, y: x or y),
        ]:
            wanted = {
                key
                for key, words in records.items()
                if predicate(a in words, b in words) and ("(" not in query or "fee" not in words)
            }
            results = invoke("search", query, "--limit", "100")["results"]
            assert sorted(hit["session_id"] for hit in results) == sorted(wanted), query
    for q in ["", " ", "absent"]:
        assert not invoke("search", q)["results"]
    for args in [
        ("show", "case-"),
        ("show", "none"),
        ("search", "--limit", "0", "foo"),
        ("search",),
    ]:
        invoke(*args, code=64)
    hit = invoke("search", "auth")["results"][0]
    show = invoke(*hit["inspect"].split()[1:])
    assert show["session_id"] == hit["session_id"] and show["messages"][0]["in_chunk"]
    other = next(key for key in records if key != show["session_id"])
    assert "belongs to session" in invoke("show", other, *hit["inspect"].split()[3:], code=64)
    current = hit["session_id"]
    matches = {key for key, words in records.items() if "auth" in words}
    for flag, expected in [
        ("--exclude-current", matches - {current}),
        ("--only-current", {current}),
        ("--include-current", matches),
    ]:
        rows = invoke("search", "auth", flag, "--limit", "100", current=current)["results"]
        assert sorted(row["session_id"] for row in rows) == sorted(expected)
    before = db.stat().st_mtime_ns, db.read_bytes()
    assert invoke("classify", "--all", "--dry-run")["interactive"] == len(records)
    assert before == (db.stat().st_mtime_ns, db.read_bytes())
    ranked = invoke("search", "auth")["results"]
    for n in range(1, len(ranked)):
        assert invoke("search", "auth", "--limit", str(n))["results"] == ranked[:n]
    assert invoke("classify", "--all")["interactive"] == len(records)


def reject_old_index():
    live = root / "live.db"
    with sqlite3.connect(live) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE sessions(session_id TEXT PRIMARY KEY)")
        writer.commit()
        for suffix in ["", "-wal"]:
            Path(str(db) + suffix).write_bytes(Path(str(live) + suffix).read_bytes())
    before = db.read_bytes(), Path(str(db) + "-wal").read_bytes()
    for args in [
        ("status",),
        ("show", "x"),
        ("search", "x"),
        ("classify",),
        ("index",),
        ("rebuild",),
    ]:
        assert "predates" in invoke(*args, code=65)
        assert before == (db.read_bytes(), Path(str(db) + "-wal").read_bytes())


def lifecycle():
    assert invoke("status")["sessions"] == 0
    assert not invoke("doctor")["healthy"]
    assert (
        invoke("search", "missing", human=True, errors=True)
        == "No sessions indexed. Run `recall index` first.\n"
    )
    invoke("show", "missing", code=64)
    assert "Database not found" in invoke("show", "missing", code=64, human=True)
    assert invoke("classify", "--dry-run")["classified"] == 0
    assert invoke("search", "missing")["results"] == []
    assert not db.exists()
    assert invoke("index")["observations"]["counts"]["sessions_stored"] == 0
    rollout = codex / "rollout-2026-01-01.jsonl"
    meta = {
        "type": "session_meta",
        "timestamp": "2026-01-01T01:02:03Z",
        "payload": {"id": "remote", "cwd": "/prod"},
    }

    def answer(role, body):
        return {"type": "response_item", "payload": {"role": role, "content": body}}

    valid = [
        meta,
        answer("user", "what is \x1b[31mred\x1b[0m?"),
        answer("assistant", "secret-red fox"),
    ]
    text = "".join(json.dumps(line) + "\n" for line in valid)
    rollout.write_bytes(text.encode() + b"secret-bad\n\xff\n{")
    for command in ("index", "index", "rebuild"):
        (issue,) = invoke(command)["parse_diagnostics"]
        assert [
            issue[k] for k in ["invalid_json_lines", "invalid_utf8_lines", "incomplete_tail_lines"]
        ] == [1, 1, 1]
    invoke("rebuild", human=True)
    assert invoke("show", "remote")["messages"][0]["text"] == "what is red?"
    assert invoke("classify", "--all")["classified"] == 0
    rollout.write_text(text)
    assert not invoke("index")["parse_diagnostics"]
    assert invoke("search", "red", "--source", "claude")["results"] == []
    assert (
        invoke("search", "red", "--project", "/prod", "--source", "codex")["results"][0][
            "session_id"
        ]
        == "remote"
    )
    rollout.chmod(0)
    try:
        assert invoke("rebuild")["parse_diagnostics"][0]["read_error"]
    finally:
        rollout.chmod(0o600)
    assert not invoke("index")["parse_diagnostics"]
    codex.rename(root / "moved")
    assert invoke("status")["sessions"] == 1
    assert invoke("index")["skipped_roots"]
    (root / "moved").rename(codex)
    rollout.unlink()
    assert invoke("index")["observations"]["counts"]["sessions_stored"] == 0


def semantic():
    for name, question, reply in [
        (
            "password",
            "How do I reset a forgotten password?",
            "Open the sign-in page and choose the reset link.",
        ),
        (
            "bread",
            "What hydration should a sourdough starter have?",
            "Feed it equal weights of flour and water.",
        ),
    ]:
        logs = [
            {"type": role, "message": {"content": body}}
            for role, body in [("user", question), ("assistant", reply)]
        ]
        (claude / (name + ".jsonl")).write_text("".join(json.dumps(line) + "\n" for line in logs))
    query = "locked out after losing credentials"
    invoke("model", "download", model=True, human=True)
    assert invoke("index", model=True)["embedded"] == 2
    assert not invoke("search", query)["results"]
    hits = invoke("search", query, model=True)
    assert hits["results"][0]["session_id"] == "password"
    spec = root / "archived.json"
    spec.write_text(json.dumps(invoke("model", "manifest")))
    assert invoke("--model-manifest", str(spec), "search", query, model=True) == hits
    assert invoke("doctor", model=True)["healthy"]
    assert invoke("status", model=True)["embedded"] == 2
    file = claude / "bread.jsonl"
    with file.open("a") as stream:
        print(json.dumps({"type": "user", "message": {"content": "Flour?"}}), file=stream)
    assert invoke("index")["preserved_embedded"] == 1
    assert invoke("index", model=True)["embedded"] == 1
    assert invoke("status")["embedded"] == 3


def query_edges():
    for name, source, path, body in [
        ("exact", "interactive", "a_b.rs", "認証 A%"),
        ("suffix", "interactive", "/app/a_b.rs", "再認証"),
        ("wildcard", "interactive", "/app/axb.rs", "認証する"),
        ("system", "automated", "/app/auto.rs", "認証する"),
    ]:
        blocks = [
            {"type": "tool_use", "name": "Edit", "input": {"file_path": path}},
            {"type": "text", "text": body},
        ]
        turn = {
            "type": "user",
            "isSidechain": source == "automated",
            "message": {"content": blocks},
            "timestamp": "2026-01-01T01:02:03Z",
            "cwd": "/%app",
        }
        (claude / (name + ".jsonl")).write_text(json.dumps(turn))
    invoke("index")
    for args, expected in [
        (["--file", "a_b.rs"], ["exact", "suffix"]),
        (["認証", "--file", "a_b.rs"], ["exact", "suffix"]),
        (
            ["認証", "--project", "/%", "--include-automated"],
            ["exact", "suffix", "system", "wildcard"],
        ),
        (['"再認証"'], ["suffix"]),
        (['"認証する"'], ["wildcard"]),
        (["A%"], ["exact"]),
        (["再認証 NOT 認証"], []),
        (["認証", "--days", str(2**63 - 1)], ["exact", "suffix", "wildcard"]),
        (["認証", "--exclude-current"], ["exact", "suffix", "wildcard"]),
    ]:
        rows = invoke("search", *args)["results"]
        assert sorted(row["session_id"] for row in rows) == expected, args
    for query in [
        "NOT test",
        "test AND NOT other",
        "認証 NOT",
        "(" * 40 + "abc OR def",
        "alpha" + " NOT beta" * 10000,
    ]:
        error = invoke("search", query, code=65)
        assert "DATA_ERROR" in error
    invoke("search", "認証", "--only-current", code=64)
    for args in [
        ["search", "認証"],
        ["search", "--file", "a_b.rs"],
        ["show", "exact"],
        ["doctor"],
        ["status", "--verbose"],
    ]:
        assert invoke(*args, human=True).strip(), args
    with sqlite3.connect(db) as con:
        con.execute("UPDATE sessions SET source='unknown' WHERE session_id='suffix'")
    assert invoke("show", "suffix")["source"] == "claude"
    assert len(invoke("search", "--file", "a_b.rs")["results"]) == 1
    assert len(invoke("search", '"認証"', incomplete=True)["results"]) == 2
    with sqlite3.connect(db) as con:
        con.executemany(
            "INSERT INTO messages(session_id,role,text) VALUES (?, 'user', ?)",
            [("exact", "needle"), ("suffix", "needle in a much longer message")],
        )
    assert invoke("search", '"needle"', "--limit", "1", incomplete=False)["results"][0][
        "session_id"
    ] == "exact"
    (claude / "suffix.jsonl").unlink()
    assert not invoke("index")["skipped_roots"]
    assert invoke("show", "suffix")["messages"]
    with closing(sqlite3.connect(db)) as con:
        (other,) = con.execute("SELECT id FROM qa_chunks WHERE session_id='wildcard'").fetchone()
    for chunk in (other, 999):
        invoke("show", "exact", "--chunk", str(chunk), "--verify", "wrong", code=64)
    db.chmod(0o444)
    root.chmod(0o555)
    try:
        assert invoke("status")["sessions"] == 4
    finally:
        root.chmod(0o755)
        db.chmod(0o644)


def question_scope():
    for sid, pairs in {
        "target": [("別件", "確定"), ("Orion 設定", "前" * 2000 + "42日で確定")],
        "other": [("Orion 設定", "保留"), ("別件", "確定")],
        "self": [("Orion 設定 確定", "保留")],
        "wild": [("A% plan", "確定")],
        "near": [("AB plan", "確定")],
    }.items():
        with (claude / f"{sid}.jsonl").open("w") as f:
            for pair in pairs:
                for role, text in zip(("user", "assistant"), pair):
                    print(json.dumps({"type": role, "message": {"content": text}}), file=f)
    invoke("index")
    for key in ["orion", "設定", "Orion 設定"]:
        [hit] = invoke("search", "確定", "--question", key, "--limit", "1")["results"]
        assert hit["session_id"] == "target"
        messages = invoke(*hit["inspect"].split()[1:])["messages"]
        assert [m["text"] for m in messages] == ["Orion 設定", "前" * 2000 + "42日で確定"]
    for query in ["確定", "(missing AND no) OR 確定"]:
        [hit] = invoke("search", query, "--question", "A%")["results"]
        assert hit["session_id"] == "wild"
    [hit] = invoke("search", "日で確定", "--question", "Orion")["results"]
    assert hit["session_id"] == "target"
    for count in (1, 500, 1000):
        query = " OR ".join(["(missing AND 仮)"] * count + ["(日で確定 AND 42)"])
        [reply] = invoke("search", query, "--question", "Orion")["results"]
        assert reply["session_id"] == "target" and "42日で確定" in reply["excerpt"]
        assert reply["inspect"] == hit["inspect"]
    mixed = " OR ".join(["仮"] + ["(missing AND 仮)"] * 1000 + ["(日で確定 AND 42)"])
    for options in [(), ("--question", "Orion")]:
        expected = invoke("search", "仮 OR (日で確定 AND 42)", *options)["results"]
        assert [row["session_id"] for row in expected] == ["target"]
        assert invoke("search", mixed, *options)["results"] == expected
    assert not invoke("search", "確定 NOT 42", "--question", "Orion")["results"]
    assert not invoke("search", "確定", "--question", "absent")["results"]
    invoke("search", "確定", "--question", " ", code=64)
    invoke("search", "--file", "a", "--question", "Orion", code=64)

    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TRIGGER stop_chunks BEFORE INSERT ON qa_chunks BEGIN SELECT RAISE(ABORT, 'stop'); END")
    turns = [
        ("user", "Nova"), ("assistant", "検討中"), ("assistant", "承認済"),
        ("user", "別件"), ("assistant", "延期"),
    ]
    with (claude / "pending.jsonl").open("w") as f:
        for role, text in turns:
            print(json.dumps({"type": role, "message": {"content": text}}), file=f)
    invoke("index", code=74, human=True)

    def check_reply(expected):
        [hit] = invoke("search", "承認済", "--question", "Nova")["results"]
        assert hit["session_id"] == "pending"
        assert not invoke("search", "延期", "--question", "Nova")["results"]
        shown = invoke(*hit["inspect"].split()[1:])
        assert [m["text"] for m in shown["messages"]] == [t for _, t in expected]

    check_reply(turns)
    with sqlite3.connect(db) as conn:
        conn.execute("DROP TRIGGER stop_chunks")
    invoke("index")
    check_reply(turns[:3])

    with sqlite3.connect(db) as conn:
        conn.executemany("INSERT INTO messages(session_id, role, text) VALUES (?, ?, ?)", [
            ("target", "user", "Atlas"),
            ("other", "assistant", "approved"),
            ("target", "assistant", "approved"),
            ("other", "user", "Atlas approved"),
            ("other", "user", "別件"),
            ("other", "assistant", "approved"),
        ])
    for query in ["approved", "ap", "(approved AND ok) OR ap"]:
        hits = invoke("search", query, "--question", "Atlas")["results"]
        assert [hit["session_id"] for hit in hits] == ["target"]


def inspect_windows():
    decision = "背景の説明。" * 180 + "結論は認証を OAuth に統一する。"
    bodies = ["plain", "\x1b[31mred\x1b[0m", "\x1b]0;hello\x07abc", "界" * 4001, decision]
    clean = ["plain", "red", "abc", "界" * 4001, decision]
    turns = [{"type": "user", "message": {"content": text}} for text in bodies]
    (claude / "one.jsonl").write_text("".join(json.dumps(t) + "\n" for t in turns))
    invoke("index")
    assert [m["text"] for m in invoke("show", "one")["messages"]] == clean
    [hit] = invoke("search", '"認証"')["results"]
    assert hit["excerpt"] == decision
    for row, word in enumerate(["plain", "red", "abc", "界", "認証"], 1):
        [found] = invoke("search", f'"{word}"')["results"]
        args = found["inspect"].split()[1:]
        if row == 1:
            first = args
        for width in [0, 1, 3, 51]:
            args[args.index("--window") + 1] = str(width)
            result = invoke(*args, "--verbose")
            assert result["window"] == min(50, width)
            expected = [
                {
                    "role": "user",
                    "text": s if i == row or len(s) <= 4000 else s[:4000] + "…",
                    "rowid": i,
                    "in_chunk": i == row,
                }
                for i, s in enumerate(clean, 1)
                if abs(i - row) <= width
            ]
            assert result["messages"] == expected, (row, width)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE qa_chunks SET src_rowid_lo=NULL WHERE id=1")
    invoke(*first, code=64)
    assert invoke("search", '"plain"')["results"][0]["inspect"] == "recall show one"
    (claude / "one-more.jsonl").write_text(json.dumps(turns[-1]) + "\n")
    invoke("index")
    for query in ['"認証"', '"OAuth"', "認証 AND OAuth"]:
        hits = invoke("search", query)["results"]
        assert len(hits) == 2
        hit = next(h for h in hits if h["session_id"] == "one")
        assert len(hit["excerpt"].encode()) <= 512 and "OAuth" in hit["excerpt"]
        shown = invoke(*hit["inspect"].split()[1:])
        assert [m["text"] for m in shown["messages"]] == [decision]


def inspect_references():
    path = claude / "alpha.jsonl"

    def write(*pairs):
        with path.open("w") as f:
            for question, answer in pairs:
                for role, text in [("user", question), ("assistant", answer)]:
                    print(json.dumps({"type": role, "message": {"content": text}}), file=f)

    def inspect(query):
        [hit] = invoke("search", query)["results"]
        return hit["inspect"].split()[1:]

    lunar = ("lunar", "moon")
    solar = ("solar", "sun")
    write(lunar, solar)
    invoke("index")
    saved = inspect('"solar"')
    invoke(*saved[:saved.index("--verify")], code=64)
    invoke("show", "alpha", "--verify", saved[-1], code=64)
    invoke("show", "alpha", "--window", "0", code=64)
    write(("intro", "start"), lunar, solar)
    invoke("index")
    assert [m["text"] for m in invoke(*saved)["messages"]] == list(solar)
    invoke("rebuild")
    assert "search" in invoke(*saved, code=64)

    answer = "界" * 5500 + "最終決定は37秒。"
    earlier = ("solar の検討を始めたときの仮の提案です。", "old")
    write(lunar, earlier, ("solar", answer), ("other", "end"))
    invoke("rebuild")
    saved = inspect('"solar"')
    for cmd in [saved, inspect('"最終決定"')]:
        assert [m["text"] for m in invoke(*cmd)["messages"]] == ["solar", answer]
    anchor = int(saved[saved.index("--chunk") + 1])
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE qa_chunks SET src_rowid_hi=src_rowid_hi+1 WHERE id=?", (anchor,))
    assert inspect('"solar"') == ["show", "alpha"]
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE qa_chunks SET src_rowid_hi=src_rowid_hi-1 WHERE id=?", (anchor,))
    write(lunar, earlier, ("solar", answer + "撤回"), ("other", "end"))
    invoke("index")
    invoke(*saved, code=64)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE messages SET role=NULL WHERE text='moon'")
    hits = invoke("search", '"lunar"')["results"]
    assert [h["session_id"] for h in hits] == ["alpha"]
    assert hits[0]["inspect"] == "recall show alpha"


def invalid_indexes():
    db.touch()
    assert invoke("status")["sessions"] == 0
    assert not invoke("search", "needle")["results"]
    assert "Database not found" in invoke("show", "missing", code=64)
    assert not invoke("doctor")["healthy"]
    db.write_bytes(b"not a db" * 40)
    assert not invoke("doctor")["healthy"]
    db.unlink()
    (claude / "item.jsonl").write_text('{"type":"user","message":{"content":"needle"}}')
    invoke("index")
    with sqlite3.connect(db) as con:
        con.execute("UPDATE embedding_identity SET fingerprint='mismatch'")
    assert not invoke("doctor")["healthy"]
    assert invoke("search", "needle")["results"][0]["session_id"] == "item"
    invoke("status", "--verbose")
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    before = db.read_bytes()
    for command in ("index", "rebuild", "classify"):
        invoke(command, code=65)
        assert con.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone() == (0, 0, 0)
        assert db.read_bytes() == before
    with sqlite3.connect(db) as con:
        con.execute("ALTER TABLE embedding_identity RENAME COLUMN fingerprint TO missing")
    assert not invoke("doctor")["healthy"]
    with sqlite3.connect(db) as con:
        con.execute("DROP TABLE parse_diagnostics")
    invoke("status", code=65)
    assert not invoke("doctor")["healthy"]
    with sqlite3.connect(db) as con:
        con.execute("ALTER TABLE qa_chunks ADD COLUMN vec_rowid_lo INTEGER")
    for args in [
        ("index",),
        ("classify", "--dry-run"),
        ("status",),
        ("show", "test"),
        ("search", "query"),
    ]:
        assert "earlier layout" in invoke(*args, code=65)
    assert not invoke("doctor")["healthy"]


def scan_changes():
    parent = "01234567-89ab-cdef-0123-456789abcdef"
    agent = claude / parent / "subagents" / "agent-one.jsonl"
    agent.parent.mkdir(parents=True)
    turn = {"type": "user", "sessionId": parent, "message": {"content": "guarded search"}}
    agent.write_text(json.dumps(turn))
    (claude / "alias.jsonl").symlink_to(agent)
    (claude / "empty.jsonl").write_text("")
    (claude / "ignored.jsonl").write_text('{"type":"progress"}\n')
    date = codex / "sessions/2026/02/02"
    date.mkdir(parents=True)
    spawn = {"thread_spawn": {"parent_thread_id": parent, "depth": 1}}
    sources = [
        ("vscode", False),
        ({"internal": "guardian"}, True),
        ({"subagent": "review"}, True),
        ({"subagent": {"other": "guardian"}}, True),
        ({"subagent": spawn}, True),
        ({"subagent": {"other": "future"}}, False),
        ({"subagent": {}}, False),
        ({"internal": "unknown"}, False),
    ]
    user = {"type": "response_item", "payload": {"role": "user", "content": "guarded search"}}

    def write(path, name, source):
        meta = {"type": "session_meta", "payload": {"id": name, "source": source}}
        path.write_text(json.dumps(meta) + "\n" + json.dumps(user) + "\n")

    for i, (source, _) in enumerate(sources):
        write(date / f"rollout-{parent}-{i}.jsonl", f"case-{i}", source)
    invoke("index", "--verbose", variables={"RUST_LOG": "recall::indexer=debug"})
    assert invoke("status")["sessions"] == len(sources) + 1
    assert invoke("classify", "--all")["automated"] == 1 + sum(auto for _, auto in sources)
    with closing(sqlite3.connect(db)) as conn:
        labels = dict(conn.execute("SELECT session_id, session_type FROM sessions"))
    assert labels["agent-one"] == "automated"
    for i, (_, automated) in enumerate(sources):
        assert labels[f"case-{i}"] == ("automated" if automated else "interactive")
    expected = [f"case-{i}" for i, (_, auto) in enumerate(sources) if not auto]
    assert sorted(r["session_id"] for r in invoke("guarded")["results"]) == expected
    assert parent in invoke("search", "guarded", "--include-automated", human=True)
    assert invoke("index", variables={"RECALL_CODEX_DIR": "relative"})["skipped_roots"]
    codex.rename(root / "hidden")
    assert invoke("index", variables={"RECALL_CODEX_ARCHIVED_DIR": str(claude)})["skipped_roots"]
    (root / "hidden").rename(codex)
    date.chmod(0)
    try:
        assert invoke("index")["skipped_roots"]
        assert invoke("status")["sessions"] == len(sources) + 1
    finally:
        date.chmod(0o755)
    edge = claude / ("d/" * 9)
    deep = edge / "d"
    deep.mkdir(parents=True)
    for folder, name in [(edge, "edge"), (deep, "deep")]:
        (folder / f"{name}.jsonl").write_text('{"type":"user","message":{"content":"boundary"}}')
    skipped = invoke("index")["skipped_roots"]
    assert [row["reason"] for row in skipped] == ["incomplete_enumeration"], skipped
    assert [r["session_id"] for r in invoke("boundary")["results"]] == ["edge"]
    path = date / f"rollout-{parent}-0.jsonl"
    write(path, "replacement", {"internal": "other"})
    invoke("index")
    assert invoke("show", "replacement")["messages"][0]["text"] == "guarded search"
    invoke("show", "case-0", code=64)
    path.write_text('{"type":"session_meta","payload":{"id":"conflict"}}')
    invoke("index")
    assert invoke("show", "replacement")["messages"]
    path.write_text('{"type":"session_meta","payload":{"id":"replacement"}}')
    invoke("index")
    assert not invoke("show", "replacement")["messages"]


def stale():
    invoke("index")
    for suffix in ["-wal", "-shm"]:
        Path(str(db) + suffix).unlink(missing_ok=True)
    wal = Path(str(db) + "-wal")
    wal.write_bytes(b"uncheckpointed")
    before = (db.read_bytes(), wal.read_bytes())
    root.chmod(0o555)
    try:
        assert "read-only" in invoke("status", human=True, errors=True)
        assert "read-only" in invoke("classify", "--dry-run", code=65)
        assert "read-only" in invoke("show", "absent", code=65)
        assert before == (db.read_bytes(), wal.read_bytes())
    finally:
        root.chmod(0o755)


def corrupt_rows():
    (claude / "unsafe\x07.jsonl").write_text('{"type":"user","message":{"content":"unsafe"}}')
    (claude / "good.jsonl").write_text('{"type":"user","message":{"content":"fresh news"}}')
    invoke("index")
    assert "unsafe" in invoke("search", "unsafe")["results"][0]["inspect"]
    assert "\x07" not in invoke("search", "unsafe", human=True)

    def sql(statement):
        with sqlite3.connect(db) as conn:
            conn.executescript(statement)

    sql(
        "ALTER TABLE sessions DROP COLUMN message_rowid_lo; ALTER TABLE sessions DROP COLUMN message_rowid_hi;"
    )
    invoke("index")
    assert invoke("show", "good")["messages"][0]["text"] == "fresh news"
    sql(
        "INSERT INTO messages VALUES(42,'user','needle'); INSERT INTO messages VALUES(NULL,'user','missing');"
    )
    assert not invoke("search", "needle")["results"]
    invoke("search", "missing", "--include-automated", code=65)
    sql("INSERT INTO session_files VALUES('good','/file'); UPDATE sessions SET file_path=x'ff'")
    assert not invoke("search", "fresh")["results"]
    assert not invoke("search", "--file", "file")["results"]
    sql("DROP TABLE session_files")
    assert "scanned-files" in invoke("search", "--file", "file", code=65)


def manifest():
    original = invoke("model", "manifest")
    path = root / "manifest"
    for key, value in [
        ("model_id", ""),
        ("revision", "main"),
        ("tokenizer_revision", "main"),
        ("model_sha256", "0"),
        ("tokenizer_sha256", "A" * 64),
        ("dimensions", 1024),
        ("implementation", "bad"),
        ("pooling", "bad"),
        ("typo", 1),
        ("model_url", "http://localhost"),
        ("tokenizer_url", "http://localhost"),
    ]:
        path.write_text(json.dumps(dict(original, **{key: value})))
        assert "invalid model manifest" in invoke("index", "--model-manifest", str(path), code=65)
        assert not db.exists()
    path.write_text(json.dumps(original))
    assert invoke("--model-manifest", str(path), "model", "manifest") == original
    cache = root / "missing"
    cache.mkdir(exist_ok=True)
    weights = cache / "model.safetensors"
    weights.write_bytes(b"not weights")
    (cache / "tokenizer.json").write_text("invalid")
    path.write_text(json.dumps(dict(original, model_url="https://127.0.0.1:9/model.safetensors")))
    invoke("--model-manifest", str(path), "model", "download", code=75)
    assert weights.read_bytes() == b"not weights"
    assert "Usage:" in invoke("--help", human=True)
    for args, option in [
        (("model", "serve"), "serve"),
        (("index", "--token-budget", "2048"), "--token-budget"),
        (("rebuild", "--forward-pause-ms", "700"), "--forward-pause-ms"),
    ]:
        assert option in invoke(*args, code=64, human=True)
    invoke(code=64)
    defaults = {"RECALL_DB": None, "RECALL_CLAUDE_DIR": None, "RECALL_CODEX_DIR": None}
    for base in [None, "", "relative", str(root / "xdg")]:
        location = root / "xdg" if base == str(root / "xdg") else root / ".local/share"
        invoke("index", variables=dict(defaults, XDG_DATA_HOME=base))
        (created,) = location.glob("recall/indexes/*/recall.db")
        created.unlink()


def streams():
    command = [binary, "--json", "model", "manifest"]
    reader, writer = os.pipe()
    os.close(reader)
    with (
        os.fdopen(writer, "wb") as pipe,
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as invalid,
    ):
        for destination, code in [(pipe, 0), (invalid, 74)]:
            result = subprocess.run(
                command,
                env={"HOME": str(root)},
                stdout=destination,
                stderr=subprocess.PIPE,
                check=False,
            )
            assert result.returncode == code
            if code:
                error = json.loads(result.stderr)["error"]
                assert error["code"] == "IO_ERROR" and not error["retryable"]
            else:
                assert result.stderr == b""


def preview():
    path = claude / "human.jsonl"
    text = "  \t質問\n" + "あ" * 75 + "\x1b[1mbcd\x1b[0m"
    path.write_text(json.dumps({"type": "user", "message": {"content": text}}))
    invoke("index")
    path.unlink()
    assert invoke("classify", "--all")["classified"] == 0
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE sessions SET session_type=NULL")
    line = "human [interactive] 質問 " + "あ" * 75 + "bc"
    assert invoke("classify", "--dry-run", human=True).splitlines()[0] == line
    assert "missing file" in invoke("classify", "--dry-run", human=True, errors=True)
    assert conn.execute("SELECT session_type FROM sessions").fetchone() == (None,)


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    db = root / "recall.db"
    claude, codex = root / "claude", root / "codex"
    claude.mkdir()
    codex.mkdir()
    globals()[sys.argv[2]]()
