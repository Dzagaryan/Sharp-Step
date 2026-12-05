#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
py="${PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
out="${1:-$(mktemp -d)}"
mkdir -p -- "$out"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for list in registration.sha256 closure.sha256 implementation.sha256 physical.sha256; do sha256sum --quiet -c "$list"; done
"$py" collect_scores.py assignments --cpus "${CPUS:-23,25}" --out "$out"
"$py" summarize.py "$out"
for f in scores/*.json; do cmp "$f" "$out/$f"; done
cmp results.json "$out/results.json"
