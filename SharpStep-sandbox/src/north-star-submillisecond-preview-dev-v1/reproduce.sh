#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
py="${PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
out="${1:-$(mktemp -d)}"
mkdir -p -- "$out"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for manifest in registration.sha256 scoring.sha256 quadrature-protocol.sha256 recordings.sha256; do
    sha256sum --quiet -c "$manifest"
done
"$py" score.py --output "$out/results.json"
cmp results.json "$out/results.json"
"$py" quadrature.py --output "$out/quadrature.json"
cmp quadrature.json "$out/quadrature.json"
