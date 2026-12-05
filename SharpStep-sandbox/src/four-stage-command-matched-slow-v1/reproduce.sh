#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c --quiet registration.sha256 inputs.sha256
taskset -c 30,31 "$py" -B match.py
taskset -c 30 "$py" -B report.py
sha256sum -c --quiet artifacts.sha256
