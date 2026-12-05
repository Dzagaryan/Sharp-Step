#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for manifest in registration.sha256 implementation.sha256 timing-protocol.sha256; do sha256sum --quiet -c "$manifest"; done
out=$(mktemp -d /tmp/sharpstep-chroma-exact.XXXXXXXX)
g++ -std=c++17 -O3 -march=native -ffp-contract=off -fno-math-errno -fPIC -shared chroma.cpp -o "$out/chroma.so"
cmp chroma.so "$out/chroma.so"
taskset -c 25 "$py" synthetic.py --out "$out"
taskset -c 25 "$py" audit.py --out "$out"
for item in frames.csv audit.json synthetic.json; do cmp "$item" "$out/$item"; done
echo "Fresh library, synthetic and all archive byte records are identical: $out"
