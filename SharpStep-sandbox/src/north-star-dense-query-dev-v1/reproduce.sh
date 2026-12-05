#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test "$#" = 1
out=$(realpath -m "$1")
[[ "$out" != "$PWD" ]]
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for f in registration operator evaluator development; do sha256sum --quiet -c "$f.sha256"; done
py=/home/robotics/controlr-rsi-repro/venv/bin/python
taskset -c 23,25,27,29 "$py" repeat.py "$out"
taskset -c 31 "$py" verify.py "$out/rays-03.json"
cmp "$out/rays-03.json" rays-03.json
