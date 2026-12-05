#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$p" after_confirmation.py
"$p" patterns.py test
"$p" fallback.py test
MPLCONFIGDIR=/tmp/sharpstep-stereo-plot "$p" figure.py
