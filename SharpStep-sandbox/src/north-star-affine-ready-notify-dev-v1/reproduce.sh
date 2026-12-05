#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for tag in registration implementation dependencies more-dependencies physical completed; do sha256sum --quiet -c "$tag.sha256"; done
py=/home/robotics/controlr-rsi-repro/venv/bin/python
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
while read -r route arm; do
 taskset -c "${SHARPSTEP_AUDIT_CPU:-30}" "$py" score.py "$route" "$arm" "$work"
 cmp "$work/$route-$arm.json" "scores/$route-$arm.json"
done < <(python3 -c 'import json; print("\n".join(" ".join(r) for r in json.load(open("design.json"))["assignments"]))')
"$py" summarize.py checked --check
"$py" compare_physics.py --check
