#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test "$#" = 1
out=$(realpath -m "$1")
[[ "$out" != "$PWD" ]]
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for f in registration evaluator; do sha256sum --quiet -c "$f.sha256"; done
py=/home/robotics/controlr-rsi-repro/venv/bin/python
taskset -c 23,25,27 "$py" measure.py "$out/scores"
taskset -c 29 "$py" aggregate.py "$out/scores" "$out/results.json"
diff -qr scores "$out/scores"
cmp results.json "$out/results.json"
