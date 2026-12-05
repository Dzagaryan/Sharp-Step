#!/usr/bin/env bash
set -euo pipefail

src=/freeze/source/restoration
p=(/isaac-sim/python.sh -B -u)
base=(--recordings /recordings --dataset /results/dataset --weights /freeze/weights --motion-library /analysis/motion)
case=10Hz_20ms-wait0
mapfile -t seeds < <("${p[@]}" -c 'import json; print(*(r["seed"] for r in json.load(open("/results/plan.json"))["recordings"]), sep="\n")')
test "${#seeds[@]}" -eq 48
nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv > /results/gpu-platform.csv
"${p[@]}" "$src/hybrid_replay.py" "${base[@]}" --split confirmation --scene covered --frames 165 \
    --cases "$case" --modes guided_kinematic_sensor_residual guided_kinematic_joint_residual \
    --shared-image-checkpoint guided_kinematic_sensor_residual --output /results/timing.json
"${p[@]}" "$src/evaluate_matched_commands.py" "${base[@]}" --split confirmation --pairs /results/event-pairs.json \
    --endpoints-only --cases "$case" --track-horizon 12 --track-stride 6 --track-oracle-seeds "${seeds[@]}" \
    --output /results/tracks.json
