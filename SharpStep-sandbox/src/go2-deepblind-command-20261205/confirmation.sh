#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
py="${SHARPSTEP_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
"$py" -Bu lock_selection.py
for split in fresh reversal; do
    "$py" -Bu geometry_study.py "$split"
    "$py" -Bu evaluate_study.py "$split" native
    "$py" -Bu coldstart.py score "$split"
    "$py" -Bu evaluate_study.py "$split" ablate
    "$py" -Bu evaluate_study.py "$split" archive
done
"$py" -Bu evaluate_study.py fresh profile
"$py" -Bu summary_stats.py
"$py" -Bu complete_stream.py
"$py" -Bu report_study.py
"$py" -Bu verify_study.py
