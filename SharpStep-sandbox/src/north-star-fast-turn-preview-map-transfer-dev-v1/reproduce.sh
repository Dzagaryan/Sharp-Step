#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
py="${PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
out="${1:-$(mktemp -d)}"
mkdir -p -- "$out"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for f in registration.sha256 implementation.sha256 sources.sha256; do sha256sum --quiet -c "$f"; done
"$py" measure.py "$out/scores" "$out/timing" --cpus "${CPUS:-25}"
"$py" aggregate.py "$out/scores" "$out/results.json"
"$py" aggregate.py "$out/timing" "$out/timing.json" --timing
"$py" independent.py "$out/scores" "$out/independent.json"
for f in scores/*.json; do cmp "$f" "$out/$f"; done
cmp results.json "$out/results.json"
cmp independent.json "$out/independent.json"
