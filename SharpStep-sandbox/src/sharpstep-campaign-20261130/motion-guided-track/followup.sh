#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in train validation transfer;do nice -n 12 taskset -c 2,4,6,7 "$py" -B extra.py "$stage" > "extra-$stage.log" 2>&1;done
nice -n 12 taskset -c 2,4,6,7 "$py" -B natural.py > natural.log 2>&1
