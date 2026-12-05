#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for f in registration implementation sources physical completed; do sha256sum --quiet -c "$f.sha256"; done
python3 audits.py --repeat
taskset -c "${SHARPSTEP_AUDIT_CPU:-26}" /home/robotics/controlr-rsi-repro/venv/bin/python summarize.py --check
python3 report.py
sha256sum --quiet -c completed.sha256
