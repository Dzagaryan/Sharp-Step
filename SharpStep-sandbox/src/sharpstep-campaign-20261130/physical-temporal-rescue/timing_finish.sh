#!/usr/bin/env bash
set -euo pipefail
export MPLCONFIGDIR=/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENCV_LOG_LEVEL=ERROR
py=../../../cache/jeplo-venv/bin/python
pids=()
for lane in 0 1; do
    taskset -c $((24+2*lane)),$((25+2*lane)) "$py" actual_cascade.py holdout "$lane" 2 > "long-timing-$lane.log" 2>&1 &
    pids+=($!)
done
taskset -c 28,29 "$py" fast_network.py holdout 0 1 > long-fast.log 2>&1 &
pids+=($!)
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
test "$status" -eq 0
taskset -c 28,29 "$py" summarize.py
