#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
sha256sum --quiet -c dependencies.sha256
sha256sum --quiet -c physical.sha256
sha256sum --quiet -c completed.sha256
python3 audits.py --repeat
taskset -c "${SHARPSTEP_AUDIT_CPU:-26}" /home/robotics/controlr-rsi-repro/venv/bin/python summarize.py --check
python3 report.py
sha256sum --quiet -c completed.sha256
