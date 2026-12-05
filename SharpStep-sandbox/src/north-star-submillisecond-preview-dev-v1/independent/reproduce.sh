#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c sources.sha256
sha256sum --quiet -c completed.sha256
taskset -c "${SHARPSTEP_AUDIT_CPU:-26}" /home/robotics/controlr-rsi-repro/venv/bin/python audit.py --check
