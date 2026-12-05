#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
for file in registration dose-protocol physical;do sha256sum --quiet -c "$file.sha256";done
for file in geometry_test.py response.py dose_score.py;do taskset -c "${SHARPSTEP_AUDIT_CPU:-28}" "$py" "$file";done
sha256sum --quiet -c completed.sha256
