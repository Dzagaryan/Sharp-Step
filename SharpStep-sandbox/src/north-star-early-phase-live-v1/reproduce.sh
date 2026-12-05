#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c scoring.sha256
if [[ "${1:-}" == "collect" ]]; then
    python3 launch.py
fi
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" score.py cases
"$py" score.py summary
"$py" event.py
python3 report.py
python3 archive.py
