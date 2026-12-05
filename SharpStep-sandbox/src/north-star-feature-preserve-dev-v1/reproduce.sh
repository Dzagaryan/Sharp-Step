#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c registered.sha256
sha256sum --quiet -c measurement-code.sha256
sha256sum --quiet -c selection-code.sha256
sha256sum --quiet -c inputs.sha256
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
nice -n 15 "$py" measure.py
nice -n 15 "$py" evaluate.py
sha256sum --quiet -c completed.sha256
