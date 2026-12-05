#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=$(realpath -m "${1:?give an output directory}")
mkdir -p "$dest"
sha256sum --quiet -c inputs.sha256
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
"$py" validator.py "$dest/profiles.json" --open28 --frames "$dest/frames.json"
"$py" comparison.py "$dest/profiles.json" "$dest/comparison.json"
"$py" face_patch.py "$dest/motor-patch.json"
"$py" strict.py "$dest/frames.json" "$dest/motor-patch.json" "$dest/strict.json"
