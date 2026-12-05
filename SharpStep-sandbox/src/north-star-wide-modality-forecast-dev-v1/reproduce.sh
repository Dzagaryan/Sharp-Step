#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
out=${1:-$(mktemp -d)}
for m in registration implementation scoring inputs;do sha256sum --quiet -c "$m.sha256";done
taskset -c "${AUDIT_CPU:-24}" "$py" run.py --out "$out"
taskset -c "${AUDIT_CPU:-24}" "$py" verify.py --out "$out"
taskset -c "${AUDIT_CPU:-24}" "$py" report.py --out "$out"
for f in fitted.json results.json predictions.json verification.json README.md;do cmp "$f" "$out/$f";done
