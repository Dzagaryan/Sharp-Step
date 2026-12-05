#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for f in registration.sha256 implementation.sha256 scoring.sha256; do sha256sum --quiet -c "$f"; done
d=$(mktemp -d /tmp/sharpstep-obslight-rep.XXXXXXXX)
"$py" launch.py "$d"
./score.sh "$d"
taskset -c 0 "$py" summarize_new.py --root "$d"
for p in data/*.json scores/*.json frame-decisions.csv model.json; do cmp "$p" "$d/$p"; done
"$py" - "$d" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);a=json.load(open('results.json'));b=json.load(open(p/'results.json'))
del a['noise_feature_cost'],b['noise_feature_cost']
assert a==b
PY
echo "12 data dossiers, four bridge scores, trained model, all policy traces and optical results reproduced: $d"
