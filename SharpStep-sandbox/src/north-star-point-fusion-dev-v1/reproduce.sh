#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=$(realpath -m "${1:?Pass a fresh output directory}")
mkdir "$dest"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c frozen.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-python}
"$py" evaluate.py train "$dest/train"
cmp "$dest/train/weights.json" train/weights.json
cmp "$dest/train/leave-one-out.json" train/leave-one-out.json
"$py" evaluate.py transfer "$dest/transfer" --model "$dest/train/weights.json"
cmp "$dest/transfer/results.json" transfer/results.json
