#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for item in registration inputs completed; do sha256sum --quiet -c "$item.sha256"; done
runner="${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
dest=$(mktemp)
trap 'rm -f "$dest"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$runner" -B rates.py "$dest" --workers "${SHARPSTEP_WORKERS:-2}"
cmp results.json "$dest"
