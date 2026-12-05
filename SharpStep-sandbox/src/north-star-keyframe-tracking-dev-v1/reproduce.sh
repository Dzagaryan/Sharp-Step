#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
for f in completed.sha256 registration.sha256 scoring.sha256 records.sha256; do sha256sum --quiet -c "$f"; done
if [[ ${1:-} == --repeat ]]; then
    out=$(mktemp -d "${TMPDIR:-/tmp}/sharpstep-keyframe-run.XXXXXXXX")
    "$py" run.py --out "$out"
    "$py" run.py --out "$out" --summary
    diff -qr scores "$out/scores"
    cmp results.json "$out/results.json"
fi
