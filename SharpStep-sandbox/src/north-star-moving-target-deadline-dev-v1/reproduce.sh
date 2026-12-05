#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for list in calibration-registration registration collector scoring inputs completed; do sha256sum --quiet -c "$list.sha256"; done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
for file in measure.py score.py bounds.py audit_render.py report.py; do taskset -c 30 "$py" "$file" > /dev/null; done
if [[ ${1:-} == --native ]]; then "$py" replicate.py; fi
sha256sum --quiet -c completed.sha256
echo 'Калибровка, все назначенные пробы, статистические границы и независимый радиансный пересчёт совпали.'
