#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
cpu=${SHARPSTEP_AUDIT_CPU:-26}
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c dependencies.sha256
sha256sum --quiet -c completed.sha256
taskset -c "$cpu" "$py" analyze.py
python3 report.py
sha256sum --quiet -c completed.sha256
echo 'Все физические каналы, пакетные байты, решения, позы и числители проверены.'
