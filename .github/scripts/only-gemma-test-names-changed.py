"""Exit successfully only for renames that keep the public CLI tests selected."""
import re
import subprocess
import sys
from pathlib import Path

path = Path("tests/gemma_cli.rs")
base = subprocess.run(["git", "show", f"{sys.argv[1]}:{path}"], capture_output=True)
if base.returncode or not path.is_file():
    sys.exit(1)

# Keep both attributes and the whole function body in the byte comparison.
header = re.compile(
    rb'^(#\[test\]\n#\[ignore = "[^"\n]*"\]\nfn )'
    rb'(public_model_cli_contract[a-zA-Z0-9_]*)(?=\(\) \{$)', re.MULTILINE
)
current = path.read_bytes()
if header.sub(rb"\1", base.stdout) != header.sub(rb"\1", current):
    sys.exit(1)

expected = sorted(match[2] for match in header.finditer(current))
listed = subprocess.check_output([
    "cargo", "llvm-cov", "--locked", "--no-report", "--test", "gemma_cli", "--",
    "--ignored", "public_model_cli_contract", "--list",
])
selected = sorted(re.findall(rb"^(.+): test$", listed, re.MULTILINE))
if not expected or selected != expected:
    sys.exit(1)
print("Only test names changed. Selected:", ", ".join(name.decode() for name in selected))
