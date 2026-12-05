#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=${1:-$(mktemp)}
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
sha256sum --quiet -c sources.sha256
"$py" verify.py "$out"
cmp "$out" checks.json
"$py" eligibility.py
"$py" sibling_selection.py
"$py" local_windows.py >/dev/null
sha256sum --quiet -c completed.sha256
