#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
env OPENBLAS_NUM_THREADS=1 /home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -B audit.py
python3 verify.py > verification.json
python3 report.py
sha256sum --quiet -c completed.sha256
