#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
for m in registration scores physical;do sha256sum --quiet -c "$m.sha256";done
taskset -c "${SHARPSTEP_AUDIT_CPU:-28}" "$py" evaluate.py
"$py" report.py
sha256sum --quiet -c completed.sha256
echo 'Шесть штатных повторов, все 24 развилки и 240 пар центров воспроизведены.'
