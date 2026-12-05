#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
out=${1:-.}
mkdir -p "$out/four"
for route in anticipate-01 anticipate-04 anticipate-02; do
  for arm in S8 C8 base8 LS; do
    while [ ! -e "../north-star-wide-adc-servo-integration-dev-v1/cases/$route-$arm/finished.txt" ]; do
      if [ -f "../north-star-wide-adc-servo-integration-dev-v1/cases/$route-$arm/failed.txt" ]; then exit 1; fi
      sleep 2
    done
  done
  taskset -c "${AUDIT_CPU:-24}" "$py" score_tracks.py "$route" S8 C8 base8 LS --output "$out/four/$route.json"
done
