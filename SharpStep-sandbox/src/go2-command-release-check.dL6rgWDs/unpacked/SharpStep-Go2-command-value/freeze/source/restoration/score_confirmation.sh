#!/usr/bin/env bash
set -euo pipefail

scripts=/freeze/source/restoration
plan="$scripts/confirmation_plan.json"
python=(/isaac-sim/python.sh -B -u)
mapfile -t image_modes < <(/usr/bin/python3 -c 'import json,sys; print(*json.load(open(sys.argv[1]))["image_modes"],sep="\n")' "$plan")
mapfile -t waits < <(/usr/bin/python3 -c 'import json,sys; print(*json.load(open(sys.argv[1]))["wait_cases"],sep="\n")' "$plan")
mapfile -t stress < <(/usr/bin/python3 -c 'import json,sys; print(*json.load(open(sys.argv[1]))["secondary_cases"],sep="\n")' "$plan")
test "${#image_modes[@]}" -eq 7
test "${#waits[@]}" -eq 6
test "${#stress[@]}" -eq 8
data=(--dataset /results/dataset --recordings /recordings)
model=(--motion-library /freeze/motion --weights /freeze/weights)
read -r primary candidate baseline < <(/usr/bin/python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["primary_case"], p["primary_candidate"], p["primary_baseline"])' "$plan")
wait_modes=(guided_imu guided_imu_command "$candidate" "$baseline")
stress_modes=(guided_imu "$candidate" "$baseline")

"${python[@]}" "$scripts/paired_benchmark.py" --recordings /recordings --output /results/dataset \
    --source-prefix exposure-restoration-confirm- --protocol /freeze/render_protocol.json
"${python[@]}" "$scripts/audit_paired_benchmark.py" --dataset /results/dataset --output /results/dataset-audit.json
for path in /recordings/exposure-restoration-confirm-*/data/metadata.json; do
    parent=$(dirname "$(dirname "$path")")
    "${python[@]}" "$scripts/audit_command_clock.py" --recording "$parent" --output "/results/clock-${parent##*/}.json"
done
"${python[@]}" "$scripts/transition_pairs.py" --recordings /recordings --source-prefix exposure-restoration-confirm- \
    --receiver-manifest /results/dataset/manifest.json --output /results/transition-pairs.json
"${python[@]}" "$scripts/evaluate_geometry.py" "${data[@]}" "${model[@]}" --split confirmation \
    --modes "${image_modes[@]}" --output /results/geometry-primary.json
"${python[@]}" "$scripts/hybrid_replay.py" "${data[@]}" "${model[@]}" --split confirmation --frames 165 --scene all \
    --cases "$primary" --modes "${image_modes[@]}" --output /results/latency-primary.json
"${python[@]}" "$scripts/compare_results.py" --geometry /results/geometry-primary.json --latency /results/latency-primary.json \
    --candidate "$primary" "$candidate" --baseline "$primary" "$baseline" --output /results/primary-decision.json
"${python[@]}" "$scripts/evaluate_feature_tracks.py" "${data[@]}" "${model[@]}" --split confirmation \
    --modes guided_image guided_imu "$baseline" guided_imu_command "$candidate" --output /results/feature-tracks.json
for mode in guided_imu_command "$candidate"; do
    "${python[@]}" "$scripts/evaluate_transitions.py" "${data[@]}" "${model[@]}" --pairs /results/transition-pairs.json \
        --mode "$mode" --output "/results/transitions-$mode.json"
done
"${python[@]}" "$scripts/evaluate_geometry.py" "${data[@]}" "${model[@]}" --split confirmation --scene obstacles --variants combined \
    --conditions "${waits[@]}" --stride 12 --modes "${wait_modes[@]}" --output /results/geometry-waits.json
"${python[@]}" "$scripts/hybrid_replay.py" "${data[@]}" "${model[@]}" --split confirmation --frames 165 \
    --cases "${waits[@]}" --modes "${wait_modes[@]}" --output /results/latency-waits.json
"${python[@]}" "$scripts/evaluate_geometry.py" "${data[@]}" "${model[@]}" --split confirmation --scene obstacles --variants combined \
    --conditions "${stress[@]}" --stride 12 --max-frames 90 --modes "${stress_modes[@]}" --output /results/geometry-stress.json
"${python[@]}" "$scripts/hybrid_replay.py" "${data[@]}" "${model[@]}" --split confirmation --frames 90 \
    --cases "${stress[@]}" --modes "${stress_modes[@]}" --output /results/latency-stress.json
