#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c registered.sha256
sha256sum --quiet -c poll-probe.sha256
sha256sum --quiet -c inputs.sha256
export OPENBLAS_NUM_THREADS=1
"${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}" audit.py
sha256sum --quiet -c completed.sha256
