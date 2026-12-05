#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
while [ ! -f scores/timings/net-49.json ] || [ ! -f scores/timings/net-50.json ] || [ ! -f verification.json ] || [ ! -f repeated/23/fast/49.json ] || [ ! -f repeated/27/fast/50.json ]; do sleep 2; done
taskset -c 31 "$py" verify_complete.py
taskset -c 31 "$py" digital_time.py
taskset -c 31 "$py" report.py
taskset -c 31 "$py" figure.py
for manifest in registration.sha256 inputs.sha256 inference.sha256 analysis.sha256 verification-code.sha256 execution.sha256 execution-code.sha256 repeat-extra.sha256; do sha256sum --quiet -c "$manifest"; done
find . -type f ! -name completed.sha256 ! -name '*.pyc' ! -path './__pycache__/*' ! -name 'seal.log' -printf '%P\n' | LC_ALL=C sort | while IFS= read -r item; do sha256sum "$item"; done > completed.sha256
sha256sum --quiet -c completed.sha256
sha256sum completed.sha256
