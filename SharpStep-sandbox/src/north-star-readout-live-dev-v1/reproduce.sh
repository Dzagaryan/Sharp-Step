#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c scoring.sha256
out="${1:-$(mktemp -d /tmp/sharpstep-readout-live.XXXXX)}"
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
taskset -c "${SHARPSTEP_ANALYSIS_CPU:-31}" "$py" score.py cases --out "$out"
taskset -c "${SHARPSTEP_ANALYSIS_CPU:-31}" "$py" score.py summary --out "$out"
taskset -c "${SHARPSTEP_ANALYSIS_CPU:-31}" "$py" close_age.py --out "$out"
diff -qr scores "$out/scores"
cmp results.json "$out/results.json"
cmp actual-close-age.json "$out/actual-close-age.json"
