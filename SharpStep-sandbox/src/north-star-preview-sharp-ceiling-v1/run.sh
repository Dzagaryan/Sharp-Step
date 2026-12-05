#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
sha256sum --quiet -c registration.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 28,29 /home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -Bu score.py
