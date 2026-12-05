#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
base="$(pwd)"
prior=../north-star-observed-light-live-dev-v1
out=${1:-$(mktemp -d /tmp/ss-light-fixed.XXXXXXXX)}
"$py" "$prior/score.py" --base "$base" --out "$out/scores" --cpus "${SHARPSTEP_ANALYSIS_CPUS:-0,2,4,6}"
"$py" "$prior/summarize.py" --base "$base" --scores "$out/scores" --original "$prior/scores" --out "$out"
diff -qr scores "$out/scores"
cmp results.json "$out/results.json"
