#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
"$py" -B repeat.py
for r in anticipate-01 anticipate-04 anticipate-02; do "$py" -B target_tracks.py "$r"; done
"$py" -B report.py
sha256sum --quiet -c completed.sha256
