#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)";cd "$here"
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while test "$(find scores/train -name '*.json' 2>/dev/null | wc -l)" -lt 40;do sleep 2;done
taskset -c 2 "$py" -B summarize.py train
sha256sum train-results.json SELECTION.json > selection.sha256
date -u -Ins > selection.time
for stage in validation transfer fork;do
    taskset -c 2,4,6,7 "$py" -B run.py "$stage" > "$stage.log" 2>&1
    taskset -c 2 "$py" -B summarize.py "$stage"
done
