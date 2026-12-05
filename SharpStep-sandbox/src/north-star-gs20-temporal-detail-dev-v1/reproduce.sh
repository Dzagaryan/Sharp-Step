#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for f in registration.sha256 method.sha256 analysis.sha256; do sha256sum --quiet -c "$f"; done
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d /tmp/sharpstep-temporal-gs20.XXXXXXXX)
"$py" launch.py "$out"
taskset -c 0 "$py" analyze_temporal.py --root "$out"
for f in scores/*.json per-window.csv per-frame.csv results.json; do cmp "$f" "$out/$f"; done
echo "All ten validation dossiers, both CSV and complete paired estimates identical: $out"
