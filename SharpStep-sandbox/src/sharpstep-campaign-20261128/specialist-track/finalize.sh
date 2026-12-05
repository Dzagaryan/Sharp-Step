#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
cd "$here"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while test "$(find scores -maxdepth 1 -name '*.json' | wc -l)" -lt 60; do sleep 5; done
taskset -c 2 "$py" -B report_values.py
taskset -c 4 "$py" -B verify.py
taskset -c 2 "$py" -B write_report.py
sha256sum results.json verification.json README.md > results.sha256
