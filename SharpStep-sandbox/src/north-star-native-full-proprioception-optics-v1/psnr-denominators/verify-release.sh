#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c completed.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
output="$(mktemp)"
trap 'rm -f "$output"' EXIT
taskset -c 27,29 "$py" -B verify-release.py > "$output"
cmp release-verification.json "$output"
