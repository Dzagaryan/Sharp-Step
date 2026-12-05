#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
out=${1:-$PWD}
mkdir -p "$out/scores" "$out/timing"
pids=()
for n in 1 2 3 4; do
  cpu=$((21+2*n))
  case $n in 1|4) turn=right;; *) turn=left;; esac
  (
    for material in stop go; do
      taskset -c "$cpu" "$py" evaluate.py "light-switch-0$n" "$turn" F8 "$material" --out "$out/scores" >"$out/0$n-$material.log" 2>&1
    done
  ) &
  pids+=($!)
done
for i in "${pids[@]}"; do wait "$i"; done
