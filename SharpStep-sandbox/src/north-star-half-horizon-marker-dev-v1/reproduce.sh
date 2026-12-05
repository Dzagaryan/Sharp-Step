#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for file in registration implementation dependencies physical completed; do sha256sum --quiet -c "$file.sha256"; done
python3 build_audit.py
python3 audits.py
py=/home/robotics/controlr-rsi-repro/venv/bin/python
taskset -c "${SHARPSTEP_AUDIT_CPU:-26}" "$py" summarize.py --check
taskset -c "${SHARPSTEP_AUDIT_CPU:-26}" "$py" summarize.py --repeat --check
python3 report.py
sha256sum --quiet -c completed.sha256
