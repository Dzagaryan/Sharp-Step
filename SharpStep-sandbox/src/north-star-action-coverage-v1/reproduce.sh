#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
analysis_python="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c completed.sha256
temp_out=$(mktemp -d)
trap 'rm -rf -- "$temp_out"' EXIT
"$analysis_python" coverage.py --output "$temp_out"
cmp results.json "$temp_out/results.json"
cmp windows.csv "$temp_out/windows.csv"
python3 validate_forks.py
python3 report.py
sha256sum --quiet -c completed.sha256
