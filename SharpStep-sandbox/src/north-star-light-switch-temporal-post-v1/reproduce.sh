#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
sha256sum -c registration.sha256
sha256sum -c method.sha256
sha256sum -c sources.sha256
(cd ../north-star-variable-light-command-optics-v1 && sha256sum -c sources.sha256 && sha256sum -c scores.sha256)
out=${1:-$(mktemp -d)}
bash run.sh "$out"
taskset -c 23 "$py" timing.py --out "$out"
taskset -c 29 "$py" evaluate.py light-switch-01 right F8 stop --repeat --out "$out/timing"
taskset -c 25 "$py" summarize.py --out "$out"
taskset -c 25 "$py" check.py --out "$out" --repeat "$PWD"
cmp checks.json "$out/checks.json"
