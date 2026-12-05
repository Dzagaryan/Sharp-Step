#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
for list in registration scoring inputs completed; do sha256sum --quiet -c "$list.sha256"; done
for stage in core positive; do taskset -c 30 "$py" score.py "$stage"; done
if [[ -f confirm-results.json ]]; then taskset -c 30 "$py" score.py confirm; fi
taskset -c 30 "$py" audit_optics.py
python3 report.py
sha256sum --quiet -c completed.sha256
echo 'Сверены все назначения, физические журналы, RGB и результаты длительных пропусков.'
