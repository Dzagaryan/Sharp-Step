#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
sha256sum --quiet -c acquisition-freeze.sha256
cpus=(24 25 26 28 29)
ids=()
for i in 0 1 2 3 4; do
    taskset -c "${cpus[$i]}" "$py" acquire.py "$i" 5 &
    ids+=("$!")
done
failed=0
for id in "${ids[@]}"; do wait "$id" || failed=1; done
if ((failed)); then exit 1; fi
taskset -c 28 "$py" fit.py
sha256sum --quiet -c fit-freeze.sha256
taskset -c 28 "$py" transfers.py confirm
sha256sum --quiet -c wall-decoder-audit.sha256
taskset -c 29 "$py" wall_verified.py
taskset -c 29 "$py" wall_parity.py
