import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory


def check(root, binary):
    logs = root / "claude"
    logs.mkdir()
    db = root / "index.db"
    env = dict(HOME=str(root), RECALL_DB=str(db), RECALL_CLAUDE_DIR=str(logs),
               RECALL_CODEX_DIR=str(root / "codex"), RECALL_MODEL_DIR=str(root / "model"))

    def run(*args):
        result = subprocess.run([binary, "--json", *args], env=env, check=True,
                                capture_output=True, text=True)
        return json.loads(result.stdout)["data"]

    def write(text):
        log.write_text(json.dumps({"type": "user", "message": {"content": text}}) + "\n")

    log = logs / "sample.jsonl"
    write("alpha")
    run("index")
    stamp = log.stat()
    write("omega")
    os.utime(log, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert log.stat().st_size == stamp.st_size
    run("index")
    assert run("show", "sample")["messages"][0]["text"] == "alpha"
    run("rebuild")
    assert run("show", "sample")["messages"][0]["text"] == "omega"
    print("Same size and mtime can hide a content change until rebuild.")

    def replacements():
        rows = []
        for text in ("old", "new"):
            write(text)
            run("rebuild")
            with sqlite3.connect(db) as conn:
                chunk, = conn.execute("SELECT id, generation, content FROM qa_chunks")
                rows.append(chunk)
        assert rows[0][0] == rows[1][0] and rows[0][2] != rows[1][2], rows
        return rows

    healthy = replacements()
    assert healthy[0][1] < healthy[1][1], healthy
    with sqlite3.connect(db) as conn:
        conn.execute("DROP TRIGGER qa_chunks_insert_generation")
    broken = replacements()
    assert broken[0][1] == broken[1][1], broken
    print("Generation with trigger", healthy, "and without", broken)


with TemporaryDirectory() as directory:
    check(Path(directory).resolve(), Path(sys.argv[1]).resolve(strict=True))
