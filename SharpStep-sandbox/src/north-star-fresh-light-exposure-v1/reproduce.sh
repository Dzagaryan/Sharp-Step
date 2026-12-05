#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d "${TMPDIR:-/tmp}/sharpstep-light.XXXXXXXX")
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c completed.sha256
pids=()
for id in 01 02 03 04; do
    "$py" measure.py "bridge-$id" --out "$out/scores" > "$out/$id.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$py" summarize.py --out "$out"
cmp results.json "$out/results.json"
cmp README.md "$out/README.md"
for f in scores/*.json; do cmp "$f" "$out/$f"; done
echo "$out"
