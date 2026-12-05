#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
sha256sum --quiet -c presentation.sha256
"$py" source_report.py
python3 event_report.py
python3 calibration_report.py
"$py" worlds.py
python3 report.py
python3 compare_reproduction.py
sha256sum scores-clock/*.json > clock-scores.sha256
sha256sum scores-live/*.json > live-scores.sha256
sha256sum registration.sha256 collector.sha256 scoring.sha256 presentation.sha256 offline-scheduling.sha256 compare_reproduction.py reproduction.json cases-records.sha256 clock-records.sha256 clock-scores.sha256 live-scores.sha256 README.md CALIBRATION.md INPUTS.md EVENTS.md results.json event-traces.json input-provenance.json worlds.json summarize_verified.sh ../north-star-acquisition-confirm-audit-v1/results.json > completed.sha256
sha256sum --quiet -c completed.sha256
