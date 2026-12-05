#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# != 1 ]]; then
    echo 'Pass a fresh output file for the repeated draws.' >&2
    exit 2
fi
target=$(realpath -m "$1")
[[ "$target" != "$PWD/results.json" ]]
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c registration.sha256
source_path="$PWD/../north-star-causal-affine-original-corpus-transfer-v1"
(cd "$source_path" && sha256sum --quiet -c "$OLDPWD/train-scores.sha256")
taskset -c 31 /home/robotics/controlr-rsi-repro/venv/bin/python calibrate.py "$target"
cmp "$target" results.json
cat stdout.txt
