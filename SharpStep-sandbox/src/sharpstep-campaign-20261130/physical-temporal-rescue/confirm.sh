#!/usr/bin/env bash
set -euo pipefail
export MPLCONFIGDIR=/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENCV_LOG_LEVEL=ERROR
py=../../../cache/jeplo-venv/bin/python
taskset -c 24,25 "$py" freeze_gate.py
sha256sum gate.json > gate.sha256
date -u +%FT%TZ > gate-utc.txt
pids=()
for lane in 0 1; do
  taskset -c $((24+2*lane)),$((25+2*lane)) "$py" experiment.py holdout "$lane" 2 > "long-$lane.log" 2>&1 &
  pids+=($!)
done
taskset -c 28,29 "$py" experiment.py anymal 0 1 > anymal.log 2>&1 &
pids+=($!)
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
