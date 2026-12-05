#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
export OPENBLAS_NUM_THREADS=1
sha256sum -c --quiet registration.sha256 model-freeze.sha256 validation-freeze.sha256 inputs.sha256
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 taskset -c 30,31 "$py" -B repeat_training.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 28 "$py" -B verify_scores.py
taskset -c 28 "$py" -B report.py
sha256sum -c --quiet artifacts.sha256
