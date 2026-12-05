#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
for f in completed.sha256 registration.sha256 code.sha256 scores.sha256; do sha256sum --quiet -c "$f"; done
if [[ ${1:-} == --repeat ]]; then
    out=$(mktemp -d "${TMPDIR:-/tmp}/sharpstep-original-motion.XXXXXXXX")
    "$py" evaluate.py --out "$out/scores"
    "$py" evaluate.py --out "$out/scores" --summary "$out/results.json"
    diff -qr scores "$out/scores"
    cmp results.json "$out/results.json"
fi
