#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for file in registration.sha256 collector.sha256 scoring.sha256 sensitivity.sha256 targeted-freeze.sha256 targeted.sha256 all-assigned-freeze.sha256; do sha256sum --quiet -c "$file"; done
if [[ "${1:-}" == "collect" ]];then python3 run.py && ./positive.sh && python3 run_target.py; fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
"$py" finish.py
"$py" all_assigned.py
"$py" target_score.py
python3 report.py
