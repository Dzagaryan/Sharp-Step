#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# != 1 ]]; then
    echo 'Pass a directory for the repeated score files.' >&2
    exit 2
fi
out=$(realpath -m "$1")
[[ "$out" != "$PWD" ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for f in registration operator evaluator selection; do
    sha256sum --quiet -c "$f.sha256"
done
taskset -c 23,25,27,29 /home/robotics/controlr-rsi-repro/venv/bin/python repeat.py "$out"
