#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c sources.sha256
./build.sh
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
out="${1:-$(mktemp -d /tmp/sharpstep-readout.XXXXX)}"
taskset -c "${SHARPSTEP_BENCH_CPU:-31}" "$py" bench.py --out "$out"
echo "$out"
