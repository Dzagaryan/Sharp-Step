#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p="${SHARPSTEP_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$p" stereo.py dev
"$p" validate.py
"$p" score.py dev
"$p" analyze.py freeze
"$p" analyze.py dev
"$p" stereo.py test
"$p" score.py test
"$p" analyze.py test
"$p" mechanism.py
"$p" patterns.py dev
"$p" patterns.py test
MPLCONFIGDIR=/tmp/sharpstep-stereo-plot "$p" figure.py
"$p" fallback.py dev
"$p" fallback.py test
"$p" tables.py
"$p" mechanism_paired.py
"$p" cheap.py
