#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c registration.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}" audit.py
sha256sum --quiet -c completed.sha256
