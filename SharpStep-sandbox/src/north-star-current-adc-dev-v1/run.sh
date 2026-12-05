#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-scores}
program=${2:-audit_adc.py}
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
paths=(../north-star-photometric-gain-dev-v1/scores/*.json)
jobs=()
for i in "${!paths[@]}"; do
    name=$(basename "${paths[i]}" .json)
    core=$((23+2*(i%2)))
    taskset -c "$core" "$py" "$program" "$name" --output "$out" > "/tmp/sharpstep-adc-${name}.log" 2>&1 &
    jobs+=("$!")
    if (( i%2==1 )); then
        wait "${jobs[0]}"; wait "${jobs[1]}"
        jobs=()
    fi
done
for pid in "${jobs[@]}"; do wait "$pid"; done
