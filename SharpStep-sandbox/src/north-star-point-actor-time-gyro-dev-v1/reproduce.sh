#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for name in completed registration selected archive; do sha256sum --quiet -c "$name.sha256"; done
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT
for type in calibrate transfer; do /home/robotics/controlr-rsi-repro/venv/bin/python -B evaluate.py "$type" "$tmp"; cmp "primary/$type.json" "$tmp/$type.json"; done
cmp primary/selection.json "$tmp/selection.json"
