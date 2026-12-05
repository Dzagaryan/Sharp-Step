#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${1:-$PWD}"
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 0 "$py" replay.py train --root "$out"
pids=()
for j in 1 2 3 4; do
    taskset -c "$((j*2-2))" "$py" replay.py "bridge-0$j" --root "$out" > "$out/replay-$j.log" 2>&1 & pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
