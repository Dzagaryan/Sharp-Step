#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
py=${SHARPSTEP_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c --quiet confirmation/implementation.sha256
sha256sum -c --quiet confirmation/readout-freeze.sha256
sha256sum -c --quiet confirmation/alternatives-v2.sha256
"$py" -B evaluate.py
"$py" -B completion.py
"$py" -B compare.py
"$py" -B old_target.py
"$py" -B alternatives.py
"$py" -B image_outcome.py measure
"$py" -B image_outcome.py aggregate
"$py" -B relocate.py
"$py" -B replay_time.py
"$py" -B precision.py
"$py" -B figure.py
"$py" -B write_report.py
