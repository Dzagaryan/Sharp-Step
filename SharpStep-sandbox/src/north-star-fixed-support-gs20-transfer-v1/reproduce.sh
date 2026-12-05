#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath -m "${1:?choose a separate output directory}")
[[ "$out" != "$PWD" ]]
mkdir -p "$out"
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for manifest in registration evaluator inputs; do sha256sum --quiet -c "$manifest.sha256"; done
"$py" evaluate.py "$out" --cpus "${CPUS:-23,25,27,29}"
"$py" summarize.py "$out"
diff -qr scores "$out/scores"
cmp results.json "$out/results.json"
taskset -c "${BENCH_CPU:-29}" "$py" bench.py "$out"
