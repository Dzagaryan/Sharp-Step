#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for tag in registration correction implementation dependencies physical completed; do sha256sum --quiet -c "$tag.sha256"; done
py=/home/robotics/controlr-rsi-repro/venv/bin/python
# Independent decode and geometry from the recorded physical trajectory without changing stored scores.
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
while read -r rid arm; do
 taskset -c "${SHARPSTEP_AUDIT_CPU:-30}" "$py" score.py "$rid" "$arm" "$work"
 cmp "$work/$rid-$arm.json" "scores/$rid-$arm.json"
done < <(python3 -c 'import json; print("\n".join(" ".join(row) for row in json.load(open("design.json"))["assignments"]))')
taskset -c "${SHARPSTEP_AUDIT_CPU:-30}" "$py" summarize.py checked --check
python3 report.py
sha256sum --quiet -c completed.sha256
