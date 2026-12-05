#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
sha256sum -c registration.sha256
sha256sum -c implementation.sha256
sha256sum -c sources.sha256
out=${1:-$(mktemp -d)}
mkdir -p "$out/scores" "$out/repeat/scores"
"$py" run.py --out "$out"
taskset -c 27 "$py" score.py light-switch-01 right F8 stop --out "$out/repeat/scores"
taskset -c 25 "$py" verify.py --out "$out"
taskset -c 25 "$py" verify_native.py --out "$out"
taskset -c 25 "$py" summarize.py --out "$out"
for f in scores/*.json verification.json native-score-check.json results.json; do cmp "$f" "$out/$f"; done
