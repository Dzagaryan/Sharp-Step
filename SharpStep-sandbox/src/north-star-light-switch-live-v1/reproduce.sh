#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
out=${1:-$(mktemp -d /tmp/ss-switch-repeat.XXXXXXXX)}
mkdir -p "$out"
"$py" doses.py --out "$out"
"$py" score.py --out "$out/scores" --cpus "${SHARPSTEP_ANALYSIS_CPUS:-0,2,4,6}"
"$py" summarize.py --scores "$out/scores" --out "$out"
python3 report.py --out "$out"
diff -qr scores "$out/scores"
for name in README.md results.json doses.json; do cmp "$name" "$out/$name"; done
