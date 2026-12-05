#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
sha256sum -c --quiet registration.sha256 gyro-registration.sha256 gyro-freeze.sha256 inputs.sha256
"$py" -B train.py --output "$scratch/weights.npz"
cmp "$scratch/weights.npz" weights.npz
"$py" -B evaluate.py "$scratch/results.json"
cmp "$scratch/results.json" results.json
"$py" -B gyro.py "$scratch/gyro-calibration.json"
cmp "$scratch/gyro-calibration.json" gyro-calibration.json
"$py" -B evaluate_gyro.py "$scratch/gyro-results.json"
cmp "$scratch/gyro-results.json" gyro-results.json
"$py" -B report.py --output-dir "$scratch"
for src in README.md grid.csv frame-witness.json; do cmp "$scratch/$src" "$src"; done
echo "PASS train, eval, gyro calibration, gyro eval, report, and input hashes."
