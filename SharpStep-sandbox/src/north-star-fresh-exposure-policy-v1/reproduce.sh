#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for f in completed.sha256 registration.sha256 implementation.sha256 scores.sha256; do sha256sum --quiet -c "$f"; done
if [[ ${1:-} == --repeat ]]; then
    dst=$(mktemp -d "${TMPDIR:-/tmp}/sharpstep-fresh-policy.XXXXXXXX")
    "${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}" policy.py --out "$dst"
    diff -qr scores "$dst/scores"
    cmp results.json "$dst/results.json"
fi
