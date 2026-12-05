#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash reproduce.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
"$py" -B compare_after_release.py
"$py" -B verify_observed.py
sha256sum --quiet -c completed.sha256
