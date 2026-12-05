#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
for list in registration frozen physical;do sha256sum --quiet -c "$list.sha256";done
sed 's/  train.py$/  train-at-freeze.py/' initial-freeze.sha256 | sha256sum --quiet -c -
for f in train.py score.py verify_repeat.py;do taskset -c "${SHARPSTEP_AUDIT_CPU:-28}" "$py" "$f";done
sha256sum --quiet -c completed.sha256
