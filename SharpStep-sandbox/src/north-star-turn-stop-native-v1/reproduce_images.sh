#!/usr/bin/env bash
set -euo pipefail
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd -- "$base/../.." && pwd)"
export PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
cd "$base"
sha256sum --quiet -c image-scorer.sha256
sha256sum --quiet -c image-score-registration.sha256
run_ids=()
for index in 0 1 2 3; do
    taskset -c "$((24+index))" "$py" score_system.py shard --index "$index" --total 4 &
    run_ids+=("$!")
done
status=0
for id in "${run_ids[@]}"; do
    wait "$id" || status=1
done
if [[ $status -ne 0 ]]; then exit "$status"; fi
"$py" score_system.py aggregate
