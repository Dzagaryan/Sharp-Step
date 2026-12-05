#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-.}
mkdir -p "$out"
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for n in 1 2 4; do
    case "$n" in
      1) mask=24 ;;
      2) mask=24,26 ;;
      4) mask=24,26,28,31 ;;
    esac
    taskset -c "$mask" "$py" benchmark.py "$n" "$out/timing-$n.json"
done
