#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
for manifest in registration.sha256 inference.sha256 analysis.sha256; do sha256sum --quiet -c "$manifest"; done
out=$(mktemp -d /tmp/sharpstep-original-restorers.XXXXXXXX)
./run-groups.sh "$out/scores"
taskset -c 25 "$py" analyze.py --root "$out" --mode full
for kind in fast net; do
    for p in scores/"$kind"/*.json; do cmp "$p" "$out/$p"; done
done
for p in per-frame.csv per-window.csv results.json; do cmp "$p" "$out/$p"; done
echo "All 40 route/group dossiers, all optical statistics and both frame/window CSVs reproduced: $out"
