#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
for f in completed.sha256 registration.sha256 implementation.sha256 trained.sha256 analysis-final.sha256 records.sha256 timing-registration.sha256 timing-code.sha256; do sha256sum --quiet -c "$f"; done
sed 's#  report.py$#  initial-report.py#' analysis.sha256 | sha256sum --quiet -c -
if [[ ${1:-} == --repeat ]]; then
    out=$(mktemp -d "${TMPDIR:-/tmp}/sharpstep-full-pose.XXXXXXXX")
    "$py" experiment.py --train --out "$out"
    cmp weights.json "$out/weights.json"
    "$py" experiment.py --out "$out"
    diff -qr scores "$out/scores"
    "$py" analyze.py "$out"
    cmp results.json "$out/results.json"
fi
