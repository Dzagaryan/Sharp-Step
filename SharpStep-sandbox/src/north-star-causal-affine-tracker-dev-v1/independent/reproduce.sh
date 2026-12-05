#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
py="${PYTHON_BIN:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for m in registration completed; do sha256sum --quiet -c "$m.sha256"; done
for f in inputs.py endpoint.py check_tracker.py summary.py;do "$py" -B "$f"; done
sha256sum --quiet -c completed.sha256
