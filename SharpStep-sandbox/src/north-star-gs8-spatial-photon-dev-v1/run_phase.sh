#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
phase=$1
out=$2
mkdir -p "$out"
pids=()
for n in 1 2 3 4; do
  cpu=$((21+2*n))
  case $n in 1|4) turn=right;; *) turn=left;; esac
  (
    for material in stop go; do
      taskset -c "$cpu" "$py" "$phase.py" "light-switch-0$n" "$turn" F8 "$material" --out "$out" >"$out/0$n-$material.log" 2>&1
    done
  ) &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
