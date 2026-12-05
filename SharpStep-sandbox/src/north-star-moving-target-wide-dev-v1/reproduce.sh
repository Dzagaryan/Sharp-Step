#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
read -ra score_cpus <<< "${SHARPSTEP_AUDIT_CPUS:-28 30}"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c scoring.sha256
sha256sum --quiet -c physical.sha256
"$py" score_all.py --cpus "${score_cpus[@]}"
taskset -c "${score_cpus[0]}" "$py" summarize.py
taskset -c "${score_cpus[0]}" "$py" verify_repeat.py
if [[ ${1:-} == --native ]]; then "$py" repeat_fresh.py "${SHARPSTEP_PHYS_CPU:-26}"; fi
sha256sum --quiet -c completed.sha256
echo 'Обе камеры, собственные траектории и все назначенные кадры подтверждены.'
