#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
sha256sum --quiet -c registration.sha256
taskset -c 28 "$py" collect_transfer.py 0 &
first=$!
taskset -c 29 "$py" collect_transfer.py 1 &
second=$!
failed=0
wait "$first" || failed=1
wait "$second" || failed=1
if ((failed)); then exit 1; fi
taskset -c 28 "$py" analyze.py
