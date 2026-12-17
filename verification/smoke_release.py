import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def check(binary, root):
    logs = root / "logs"
    logs.mkdir()
    (root / "codex").mkdir()
    env = {
        "HOME": str(root),
        "RECALL_CLAUDE_DIR": str(logs),
        "RECALL_CODEX_DIR": str(root / "codex"),
        "RECALL_MODEL_DIR": str(root),
    }

    def run(*args):
        output = subprocess.check_output([binary, "--json", *args], cwd=root, env=env)
        return json.loads(output)["data"]

    spec = run("model", "manifest")
    width = spec["dimensions"]
    weights = b"".join(
        struct.pack("<e", float(i == j)) for i in (0, 1, 1) for j in range(width)
    )
    header = json.dumps({"embedding.weight": {
        "dtype": "F16", "shape": [3, width], "data_offsets": [0, len(weights)]
    }}).encode()
    model = struct.pack("<Q", len(header)) + header + weights
    tokenizer = json.dumps({
        "version": "1.0",
        "pre_tokenizer": {"type": "Whitespace"},
        "model": {"type": "WordLevel", "unk_token": "[UNK]",
                  "vocab": {"[UNK]": 0, "bicycle": 1, "bike": 2}}
    }).encode()
    (root / "model.safetensors").write_bytes(model)
    (root / "tokenizer.json").write_bytes(tokenizer)
    spec["model_sha256"] = hashlib.sha256(model).hexdigest()
    spec["tokenizer_sha256"] = hashlib.sha256(tokenizer).hexdigest()
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(spec))
    env["RECALL_MODEL_MANIFEST"] = str(manifest)

    (logs / "ride.jsonl").write_text(
        '{"type":"user","message":{"content":"bicycle"}}\n'
        '{"type":"assistant","message":{"content":"bicycle"}}\n'
    )
    assert run("index")["embedded"] == 1
    assert run("search", '"bicycle"')["results"][0]["session_id"] == "ride"
    env["RECALL_MODEL_DIR"] = str(root / "missing")
    assert run("search", "bike")["results"] == []
    env["RECALL_MODEL_DIR"] = str(root)
    assert run("search", "bike")["results"][0]["session_id"] == "ride"
    assert run("show", "ride")["messages"][0]["text"] == "bicycle"


with tempfile.TemporaryDirectory() as directory:
    check(Path(sys.argv[1]).resolve(), Path(directory))
