#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d "${TMPDIR:-/tmp}/sharpstep-reproject.XXXXXXXX")
"$py" predict.py --out "$out/predictions"
for p in predictions/*.npz; do cmp "$p" "$out/$p"; done
pids=()
for routes in "01 03" "02 04"; do
    (for id in $routes; do "$py" measure.py "bridge-$id" --pred "$out/predictions" --out "$out/scores"; done)&
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$py" summarize.py --out "$out"
for p in scores/*.json results.json README.md; do cmp "$p" "$out/$p"; done
echo "$out"
