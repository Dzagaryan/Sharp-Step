#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -Bu downstream.py --repeat
/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -B report.py
sha256sum --quiet -c completed.sha256
