#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 - "$tmp/run.py" <<'PY'
from pathlib import Path
import sys

files = {p: Path(p).read_text() for p in ("airdiffusers/__init__.py", "tests/test_h3.py")}
Path(sys.argv[1]).write_text(f"files = {files!r}\n" + """
from pathlib import Path
import os
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as work:
    for name, content in files.items():
        path = Path(work) / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "diffusers==0.43.0", "accelerate", "safetensors"], check=True)
    print(subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv"], text=True))
    os.environ["AIRDIFFUSERS_DEVICE"] = "cuda:0"
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                   cwd=work, capture_output=True, text=True)
    print(result.stdout, result.stderr, flush=True)
    result.check_returncode()
""")
PY
colab --public-api run --gpu T4 "$tmp/run.py"
