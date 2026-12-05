#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
out=${1:-.}
cpu=${AUDIT_CPU:-24}
taskset -c "$cpu" "$py" verify_outputs.py "$out"/pairs/*.json --out "$out/receipt.json"
taskset -c "$cpu" "$py" paired_prefix.py "$out"/pairs/*.json --out "$out/prefix.json"
taskset -c "$cpu" "$py" validate_geometry.py "$out/history.json" "$out"/pairs/*.json "$out"/four/*.json --out "$out/surfaces.json"
taskset -c "$cpu" "$py" aggregate.py "$out"/pairs/*.json --out "$out/aggregate.json"
taskset -c "$cpu" "$py" report.py --out "$out"
taskset -c "$cpu" "$py" overview.py --out "$out"
