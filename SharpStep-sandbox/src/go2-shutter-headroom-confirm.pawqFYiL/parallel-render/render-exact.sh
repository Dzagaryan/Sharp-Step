#!/usr/bin/env bash
set -euo pipefail

src=/freeze/source/restoration
p=(/isaac-sim/python.sh -B -u)
base=(--recordings /recordings --dataset /results/dataset --weights /freeze/weights --motion-library /analysis/motion)
case=10Hz_20ms-wait0
mapfile -t seeds < <("${p[@]}" -c 'import json; print(*(r["seed"] for r in json.load(open("/results/plan.json"))["recordings"]), sep="\n")')
test "${#seeds[@]}" -eq 48
"${p[@]}" "$src/paired_benchmark.py" --recordings /recordings --source-prefix exposure-command-value-confirm- \
    --protocol /results/render.json --output /results/dataset
"${p[@]}" "$src/audit_paired_benchmark.py" --dataset /results/dataset --output /results/dataset-audit.json
"${p[@]}" "$src/transition_pairs.py" --recordings /recordings --source-prefix exposure-command-value-confirm- \
    --receiver-manifest /results/dataset/manifest.json --output /results/event-pairs.json
