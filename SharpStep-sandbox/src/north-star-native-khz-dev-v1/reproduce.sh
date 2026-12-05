#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for list in registration collector scoring optics-code inputs completed; do sha256sum --quiet -c "$list.sha256"; done
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
taskset -c 26 "$py" archive_audit.py
taskset -c 26 "$py" score.py
taskset -c 26,28 "$py" optical.py
"$py" report.py
sha256sum --quiet -c completed.sha256
echo 'Проверены 6 нативных траекторий, все каналы доставки и 1008 радиансных кадров.'
