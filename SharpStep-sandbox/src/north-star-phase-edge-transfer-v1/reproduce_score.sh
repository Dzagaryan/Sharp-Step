#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c score-registration.sha256
sha256sum --quiet -c score-parity.sha256
sha256sum --quiet -c score-technical.sha256
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
"$py" score_transfer.py cases
"$py" score_transfer.py clock
"$py" score_summary_fix.py
