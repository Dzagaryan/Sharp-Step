#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for manifest in registration.sha256 collector.sha256 scoring.sha256 inputs.sha256 completed.sha256; do
    sha256sum --quiet -c "$manifest"
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_exe=${SHARPSTEP_SCORE_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
taskset -c "${SHARPSTEP_SCORE_CORE:-29}" "$python_exe" score.py
taskset -c "${SHARPSTEP_SCORE_CORE:-29}" "$python_exe" secondary.py
sha256sum --quiet -c completed.sha256
echo '9 физических записей и результаты покадрового пересчёта подтверждены.'
