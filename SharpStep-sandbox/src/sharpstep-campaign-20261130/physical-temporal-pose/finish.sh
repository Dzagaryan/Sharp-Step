#!/usr/bin/env bash
set -euo pipefail
py=../../../cache/jeplo-venv/bin/python
export MPLCONFIGDIR=/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENCV_LOG_LEVEL=ERROR
taskset -c 24,25 "$py" choose_profile.py
sha256sum selection.json > selection.sha256
date -u +%FT%TZ > selection-utc.txt
pids=()
for lane in 0 1; do
    taskset -c $((24+2*lane)),$((25+2*lane)) "$py" octo.py holdout "$lane" 2 > "long-$lane.log" 2>&1 &
    pids+=($!)
done
(
    for tag in 2024-11-25-16-36-19 2024-11-11-12-42-47 2024-11-15-14-14-12 2024-12-09-09-34-43; do
        taskset -c 28,29 "$py" anymal_pose.py "$tag"
    done
) > anymal.log 2>&1 &
pids+=($!)
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
test "$status" -eq 0
taskset -c 28,29 "$py" aggregate_pose.py
taskset -c 28,29 "$py" exposure_inventory.py
