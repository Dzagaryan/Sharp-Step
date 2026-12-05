#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
for m in registration preparation fit trained evaluation inputs completed; do sha256sum --quiet -c "$m.sha256"; done
d=$(mktemp -d /tmp/sharpstep-train-lk-XXXXXX)
trap 'rm -rf -- "$d"' EXIT
python3 prepare_all.py "$d/patches"
for p in patches/*.npz; do cmp "$p" "$d/$p"; done
python3 fit_all.py "$d/patches" "$d/weights"
for p in weights/*; do cmp "$p" "$d/$p"; done
taskset -c 26 "$py" -B evaluate.py 41 --destination "$d"
cmp scores/41.json "$d/scores/41.json"
taskset -c 26 "$py" -B training_diagnostic.py
taskset -c 26 "$py" -B aggregate.py validation
python3 report.py
sha256sum --quiet -c completed.sha256
echo 'Повторены 40 TRAIN, четыре обучения, VAL-эпизод и решение о TEST.'
