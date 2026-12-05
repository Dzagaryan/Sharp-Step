#!/usr/bin/env bash
set -euo pipefail

src=/freeze/source/restoration
p=(/isaac-sim/python.sh -B -u)
base=(--recordings /recordings --dataset /results/dataset --weights /freeze/weights --motion-library /analysis/motion)
case=10Hz_20ms-wait0
mapfile -t seeds < <("${p[@]}" -c 'import json; print(*(r["seed"] for r in json.load(open("/results/plan.json"))["recordings"]), sep="\n")')
test "${#seeds[@]}" -eq 48
"${p[@]}" "$src/evaluate_matched_commands.py" "${base[@]}" --split confirmation --pairs /results/event-pairs.json \
    --endpoints-only --cases "$case" --track-horizon 12 --track-stride 6 --track-oracle-seeds "${seeds[@]}" \
    --output /results/tracks.json
