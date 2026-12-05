#!/bin/bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for stage in "prepare.py train" "train.py" "prepare.py validation" "evaluate.py" "diagnose.py" "audit.py";do
    read -ra parts <<< "$stage"
    taskset -c 10,12,14 "$py" -B "${parts[@]}"
done
