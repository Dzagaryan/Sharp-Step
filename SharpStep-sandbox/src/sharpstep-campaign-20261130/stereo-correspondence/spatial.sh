#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=${SHARPSTEP_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$p" alternatives.py dev
"$p" alternatives.py fresh
