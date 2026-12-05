#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c completed.sha256
runner="${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
out=$(mktemp)
trap 'rm -f "$out"' EXIT
"$runner" -B analyze.py "$out"
cmp results.json "$out"
