#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
sha256sum -c registration.sha256
sha256sum -c implementation.sha256
(cd ../north-star-variable-light-command-optics-v1 && sha256sum -c sources.sha256 && sha256sum -c scores.sha256)
out=${1:-$(mktemp -d)}
mkdir -p "$out/scores" "$out/repeat"
bash run.sh evaluate "$out/scores"
taskset -c 23 "$py" evaluate.py light-switch-01 right F8 stop --out "$out/repeat"
taskset -c 25 "$py" summarize.py --out "$out"
taskset -c 25 "$py" pooled.py --out "$out"
taskset -c 25 "$py" verify.py --out "$out"
for f in scores/*.json results.json inclusive-psnr.json checks.json; do cmp "$f" "$out/$f"; done
