#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
out="${1:-$(mktemp -d)}"
py="${PYTHON_BIN:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for t in registration inputs completed; do sha256sum --quiet -c "$t.sha256"; done
mkdir -p -- "$out"
"$py" -B score.py "$out/results.json" --cpu "${OPTICS_CPUS:-14,16,18}"
cmp results.json "$out/results.json"
"$py" -B verify.py
