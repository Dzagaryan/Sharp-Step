#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath -m "${1:?choose an empty output folder}")
[[ "$out" != "$PWD" ]]
mkdir -p "$out"
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for manifest in registration operator evaluator inputs; do sha256sum --quiet -c "$manifest.sha256"; done
"$py" score.py "$out" --cpus "${CPUS:-23,25,27,29}"
"$py" aggregate.py "$out"
diff -qr scores "$out/scores"
cmp results.json "$out/results.json"
taskset -c "${BENCH_CPU:-29}" "$py" check.py "$out"
cmp behavior.json "$out/behavior.json"
taskset -c "${BENCH_CPU:-29}" "$py" single_time.py "$out"
