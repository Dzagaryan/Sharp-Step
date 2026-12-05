#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c scorer.sha256
sha256sum --quiet -c inputs.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -Bu collect.py
/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -B report.py
sha256sum --quiet -c completed.sha256
