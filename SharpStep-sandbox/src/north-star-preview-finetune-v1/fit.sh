#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
sha256sum --quiet -c registration.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
taskset -c 0,2,4,6,16,18,20 "$py" -Bu capture_train.py > capture.log 2>&1
taskset -c 0,2,4,6 "$py" -Bu train.py > training.log 2>&1
