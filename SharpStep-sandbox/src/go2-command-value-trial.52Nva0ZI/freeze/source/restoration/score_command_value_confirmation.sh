#!/usr/bin/env bash
set -euo pipefail

src=/freeze/source/restoration
plan=/freeze/plan.json
p=(/isaac-sim/python.sh -B -u)
mapfile -t primary < <("${p[@]}" -c 'import json; print(*json.load(open("/freeze/plan.json"))["primary_cases"],sep="\n")')
mapfile -t secondary < <("${p[@]}" -c 'import json; print(*(r["case"] for r in json.load(open("/freeze/plan.json"))["secondary_cases"]),sep="\n")')
mapfile -t oracle_seeds < <("${p[@]}" -c 'import json; print(*json.load(open("/freeze/plan.json"))["headroom_seeds"],sep="\n")')
read -r horizon stride < <("${p[@]}" -c 'import json; p=json.load(open("/freeze/plan.json")); print(p["track_horizon"],p["track_stride"])')
test "${#primary[@]}" -ge 2
test "${#oracle_seeds[@]}" -gt 0
mode=guided_kinematic_sensor_residual
trial=(--recordings /recordings --dataset /results/dataset --motion-library /freeze/motion --weights /freeze/weights)
prefix=exposure-command-value-confirm-

"${p[@]}" "$src/paired_benchmark.py" --recordings /recordings --source-prefix "$prefix" \
    --protocol /freeze/render.json --output /results/dataset
"${p[@]}" "$src/audit_paired_benchmark.py" --dataset /results/dataset --output /results/dataset-audit.json
"${p[@]}" "$src/transition_pairs.py" --recordings /recordings --source-prefix "$prefix" \
    --receiver-manifest /results/dataset/manifest.json --output /results/event-pairs.json
for path in /recordings/"$prefix"*/data/metadata.json; do
    parent=$(dirname "$(dirname "$path")")
    "${p[@]}" "$src/audit_command_clock.py" --recording "$parent" --output "/results/clock-${parent##*/}.json"
done
nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv > /results/gpu-platform.csv
"${p[@]}" "$src/hybrid_replay.py" "${trial[@]}" --split confirmation --scene covered --frames 165 \
    --cases "${primary[@]}" --modes "$mode" guided_kinematic_joint_residual \
    --shared-image-checkpoint "$mode" --output /results/latency-covered.json
"${p[@]}" "$src/evaluate_matched_wait.py" "${trial[@]}" --split confirmation --scene covered \
    --policy /freeze/policy --timing /results/latency-covered.json \
    --fixed-cases "${primary[@]:1:${#primary[@]}-2}" \
    --track-horizon "$horizon" --track-stride "$stride" --output /results/adaptive-wait.json
"${p[@]}" "$src/score_command_frontier.py" --replay /results/adaptive-wait.json \
    --manifest /results/dataset/manifest.json --output /results/frontier.json
"${p[@]}" "$src/evaluate_matched_commands.py" "${trial[@]}" --split confirmation \
    --pairs /results/event-pairs.json --joint-controls --cases "${primary[0]}" \
    --track-horizon "$horizon" --track-stride "$stride" --track-oracle-seeds "${oracle_seeds[@]}" \
    --output /results/joint-controls.json
"${p[@]}" "$src/evaluate_matched_commands.py" "${trial[@]}" --split confirmation \
    --pairs /results/event-pairs.json --endpoints-only --cases "${secondary[@]}" \
    --track-horizon "$horizon" --track-stride "$stride" --output /results/secondary.json
"${p[@]}" "$src/evaluate_restore_oracle.py" "${trial[@]}" --split confirmation \
    --seeds "${oracle_seeds[@]}" --case "${primary[0]}" --mode "$mode" --maneuver-onsets \
    --stride 12 --output /results/headroom.json
test -s "$plan"
