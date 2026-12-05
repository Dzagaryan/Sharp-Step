#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for f in completed.sha256 registration.sha256 code.sha256; do sha256sum --quiet -c "$f"; done
if [[ ${1:-} == --repeat ]]; then
    dst=$(mktemp -d "${TMPDIR:-/tmp}/sharpstep-pre-blur.XXXXXXXX")
    "${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}" study.py --out "$dst"
    cmp predictions.json "$dst/predictions.json"
    cmp results.json "$dst/results.json"
fi
