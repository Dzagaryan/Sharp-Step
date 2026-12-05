#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
for f in completed.sha256 registration.sha256 final-code.sha256 dependencies.sha256 scores.sha256; do sha256sum --quiet -c "$f"; done
sed 's#  transfer.py$#  initial-transfer.py#' implementation.sha256 | sha256sum --quiet -c -
if [[ ${1:-} == --repeat ]]; then
    dst=$(mktemp -d "${TMPDIR:-/tmp}/sharpstep-five-transfer.XXXXXXXX")
    "$py" transfer.py --out "$dst"
    "$py" transfer.py --out "$dst" --summary
    diff -qr scores "$dst/scores"
    cmp results.json "$dst/results.json"
fi
