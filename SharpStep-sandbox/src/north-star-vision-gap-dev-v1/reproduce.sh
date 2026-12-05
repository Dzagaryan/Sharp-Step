#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for list in scope registration collector scoring references physical completed; do
    sha256sum --quiet -c "$list.sha256"
done
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_SCORE_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
taskset -c "${SHARPSTEP_SCORE_CORE:-26}" "$py" score.py
"$py" report.py
sha256sum --quiet -c completed.sha256
echo 'Проверены 24 физические ветви и полностью воспроизведены результаты по каждому назначению.'
