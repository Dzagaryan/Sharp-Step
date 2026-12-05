#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c completed.sha256
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c inputs.sha256
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
runner=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
"$runner" -B measure.py "$out/results.json"
cmp results.json "$out/results.json"
"$runner" -B verify.py "$out/verified-summary.json"
cmp verified-summary.json "$out/verified-summary.json"
