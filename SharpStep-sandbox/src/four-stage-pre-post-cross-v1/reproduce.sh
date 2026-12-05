#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
sha256sum -c --quiet registration.sha256 inputs.sha256
"$py" -B cross.py
"$py" -B report.py
sha256sum -c --quiet outputs.sha256
