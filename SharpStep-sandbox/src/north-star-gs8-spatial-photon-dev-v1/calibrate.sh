#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=/home/robotics/controlr-rsi-repro/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p calibration
pids=()
for n in 1 2 3 4; do
  mapfile -t ids < <(seq "$n" 4 50)
  taskset -c "$((21+2*n))" "$py" samples.py "${ids[@]}" >"training-$n.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
