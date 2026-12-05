#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for list in registration code inputs completed; do sha256sum --quiet -c "$list.sha256"; done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
cpu=${SHARPSTEP_OPERATOR_CPU:-30}
d=$(mktemp -d /tmp/sharpstep-full-operator-XXXXXXXX)
trap 'rm -rf -- "$d"' EXIT
taskset -c "$cpu" "$py" -B run.py --clip 51 --out "$d"
cmp "$d/scores/51.json" scores/51.json
taskset -c "$cpu" "$py" -B check.py
taskset -c "$cpu" "$py" -B summarize.py
python3 report.py
sha256sum --quiet -c completed.sha256
echo 'Оператор, обе причинные руки без истины, агрегаты и архив проверены.'
