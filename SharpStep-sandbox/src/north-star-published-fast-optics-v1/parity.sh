#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${1:-$PWD}"
cpu="${SHARPSTEP_DEEPBLIND_CPU:-24}"
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
work=$(mktemp -d /tmp/sharpstep-deepblind-parity.XXXXXXXX)
trap 'rm -f "$work/intermediate.npz"; rmdir "$work"' EXIT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=2
for mode in torch keras; do nice -n 5 taskset -c "$cpu" "$py" parity.py "$mode" "$work" --out "$out"; done
