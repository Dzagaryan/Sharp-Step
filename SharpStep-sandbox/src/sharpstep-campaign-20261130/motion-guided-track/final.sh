#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while test "$(find confirm/scores/confirmation -name '*.json' 2>/dev/null | wc -l)" -lt 30 || test "$(find natural/scores -name '*.json' 2>/dev/null | wc -l)" -lt 40; do sleep 2;done
taskset -c 4 "$py" -B verify.py
taskset -c 2 "$py" -B latency.py
taskset -c 2 "$py" -B closing.py
taskset -c 2 "$py" -B report.py
sha256sum results.json verification.json isolated-latency.json README.md > results.sha256
