#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out="${1:-$PWD/scores}"
for group in fast net; do
    taskset -c 24 "$py" run.py --group "$group" --out "$out" --lane 0 > "$out-$group-0.log" 2>&1 & p0=$!
    taskset -c 25 "$py" run.py --group "$group" --out "$out" --lane 1 > "$out-$group-1.log" 2>&1 & p1=$!
    wait "$p0"
    wait "$p1"
done
