#!/usr/bin/env bash
set -eu
study_python=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while [ "$(find images -maxdepth 1 -name '*.npz' | wc -l)" -lt 80 ]; do sleep 3; done
taskset -c 10 "$study_python" -B measure.py fit > fit.log 2>&1
taskset -c 10,12,14 "$study_python" -B measure.py train > measure-train.log 2>&1
taskset -c 10 "$study_python" -B choose_model.py freeze
taskset -c 10 "$study_python" -B choose_model.py train > training.log 2>&1
taskset -c 10,12,14 "$study_python" -B acquire.py validation > acquire-val.log 2>&1
taskset -c 10,12,14 "$study_python" -B measure.py validation > measure-val.log 2>&1
taskset -c 10 "$study_python" -B choose_model.py validation > validation.log 2>&1
