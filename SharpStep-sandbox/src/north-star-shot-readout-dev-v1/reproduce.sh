#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
sha256sum --quiet -c inputs.sha256
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sim_py="${SHARPSTEP_SIM_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
if [[ "$#" -eq 0 ]]; then
  "$sim_py" verify.py
else
  "$sim_py" bench.py --out "$1"
  "$sim_py" verify.py --result "$1/results.json"
fi
