#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for manifest in registration collector scoring replication-scope physical completed; do
    sha256sum --quiet -c "$manifest.sha256"
done
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
taskset -c 30 "$py" score.py
"$py" report.py
if [[ ${1:-} == --native ]]; then
    "$py" replicate.py
fi
sha256sum --quiet -c completed.sha256
echo 'Проверены все нативные записи, детекции, моторные воздействия и таблицы.'
