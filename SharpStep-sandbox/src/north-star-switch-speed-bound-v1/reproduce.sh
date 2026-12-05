#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d "${TMPDIR:-/tmp}/sharpstep-switch-clock.XXXXXXXX")
"$py" analyze.py --out "$out" --pilot
"$py" analyze.py --out "$out"
"$py" report.py --out "$out"
for f in pilot.csv pilot.json switch.csv switch.json README.md; do cmp "$f" "$out/$f"; done
echo "$out"
