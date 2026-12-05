#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for manifest in registration.sha256 ties.sha256 operator.sha256 scoring.sha256 statistics.sha256 timing-protocol.sha256; do sha256sum --quiet -c "$manifest"; done
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d /tmp/sharpstep-directional-repeat.XXXXXXXX)
taskset -c 24 "$py" score.py --out "$out/scores" --lane 0 > "$out/lane0.log" & p0=$!
taskset -c 25 "$py" score.py --out "$out/scores" --lane 1 > "$out/lane1.log" & p1=$!
wait "$p0"
wait "$p1"
taskset -c 25 "$py" evaluate.py --out "$out"
for name in scores/*.json results.json per-frame.csv per-window.csv; do cmp "$name" "$out/$name"; done
echo "21 case dossiers, statistics and both CSV files are identical. New run: $out"
