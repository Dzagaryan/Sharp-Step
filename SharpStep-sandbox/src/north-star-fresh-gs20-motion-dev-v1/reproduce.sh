#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
cpu=${SHARPSTEP_OPTICAL_CPU:-26}
for m in registration optics scoring inputs completed; do sha256sum --quiet -c "$m.sha256"; done
taskset -c "$cpu" "$py" audit.py
for key in bridge-01 bridge-02 bridge-03 bridge-04; do
    if [[ -f "physical/$key/native-events.npz" ]]; then taskset -c "$cpu" "$py" score.py "$key"; fi
done
taskset -c "$cpu" "$py" summarize.py
python3 report.py
sha256sum --quiet -c completed.sha256
echo 'Повторены все окна, нативные счётчики, оптика, шум и агрегаты.'
