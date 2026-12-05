#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
out=$(mktemp -d /tmp/sharpstep-adc-check.XXXXXXXX)
./run.sh "$out/main"
"$py" summarize.py --scores "$out/main" --out "$out/results.json"
./run.sh "$out/equal" equal_access.py
"$py" equal_access.py --output "$out/equal" > "$out/equal-results.json"
cmp equal-results.json "$out/equal-results.json"
"$py" - "$out" <<'PY'
from pathlib import Path
import json,sys
from verify import check
folder=Path(sys.argv[1])
for p in Path("scores").glob("*.json"):
    check(p,folder/"main"/p.name)
for p in Path("equal-scores").glob("*.json"):
    assert p.read_bytes()==(folder/"equal"/p.name).read_bytes()
a=json.loads(Path("results.json").read_text());b=json.loads((folder/"results.json").read_text())
a.pop("timing");b.pop("timing");assert a==b
PY
