#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
cpu=${SHARPSTEP_AUDIT_CPU:-26}
sha256sum --quiet -c protocol.sha256
sha256sum --quiet -c optics-protocol.sha256
sha256sum --quiet -c sources.sha256
for script in audit.py optics.py events.py; do taskset -c "$cpu" "$py" "$script"; done
sha256sum --quiet -c completed.sha256
echo 'Покадровые журналы, интервенции, видимость и моторные STOP воспроизведены.'
