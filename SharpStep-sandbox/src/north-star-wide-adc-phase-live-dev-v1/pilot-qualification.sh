#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
taskset -c 2 "$py" -Bu audit.py cases anticipate-01 red S0 >audit-S0.log 2>&1 &
p=$!
taskset -c 4 "$py" -Bu audit.py cases anticipate-01 red S7 >audit-S7.log 2>&1 &
q=$!
wait "$p"
wait "$q"
python3 qualify.py cases
python3 launch.py main_order cases
