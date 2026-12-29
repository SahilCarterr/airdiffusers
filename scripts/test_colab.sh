#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 - "$tmp/run.py" <<'PY'
from pathlib import Path
import sys

files = {str(p): p.read_text() for d in ("airdiffusers", "tests") for p in Path(d).glob("*") if p.suffix in (".py", ".json")}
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
                    "diffusers==0.43.0", "accelerate", "safetensors", "transformers==5.27.1"], check=True)
    print(subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv"], text=True))
    os.environ["AIRDIFFUSERS_DEVICE"] = "cuda:0"
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                   cwd=work, capture_output=True, text=True)
    print(result.stdout, result.stderr, flush=True)
    result.check_returncode()
""")
PY
for gpu in G4 A100 L4 T4; do
    echo "Requesting $gpu"
    if COLAB_CLI_ASSIGN_RETRIES=0 colab run --gpu "$gpu" --timeout 900 "$tmp/run.py" >"$tmp/log" 2>&1; then
        cat "$tmp/log"
        exit 0
    fi
    cat "$tmp/log" >&2
    # Fall back on allocation failures only. Never retry a failed test on another GPU.
    if grep -q 'Session READY' "$tmp/log" || ! grep -Eiq 'allocat|capacity|unavailable|too many.*sessions' "$tmp/log"; then
        exit 1
    fi
done
exit 1
