#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
for s in registration fallback-registration fixed-rays-design archive completed; do sha256sum --quiet -c "$s.sha256"; done
"$py" deployment.py
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
taskset -c "${SHARPSTEP_AUDIT_CPU:-28}" "$py" -B fallback.py "$work/fallback.json"
cmp "$work/fallback.json" fallback-results.json
taskset -c "${SHARPSTEP_AUDIT_CPU:-28}" "$py" -B run_fixed.py "$work/fixed.json"
cmp "$work/fixed.json" fixed-rays.json
"$py" -B fallback_report.py --check
