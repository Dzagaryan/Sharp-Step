#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 8<../north-star-window-live-v1/station.lock
flock -x 8
py="/home/robotics/controlr-rsi-repro/venv/bin/python"
for f in registration integration scoring presentation; do sha256sum --quiet -c "$f.sha256"; done
"$py" score_bridge.py cases --cpus 0,2,4,6
"$py" score_bridge.py summary
python3 archive.py
sha256sum --quiet -c cases-records.sha256
python3 report.py
SHARPSTEP_ANALYSIS_CPUS=0,2,4,6 ./reproduce.sh
sha256sum scores/*.json > scores.sha256
sha256sum registration.sha256 integration.sha256 scoring.sha256 presentation.sha256 cases-records.sha256 scores.sha256 results.json README.md verify.sh > completed.sha256
sha256sum --quiet -c completed.sha256
