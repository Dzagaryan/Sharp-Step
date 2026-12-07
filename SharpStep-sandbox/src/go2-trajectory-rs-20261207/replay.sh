#!/bin/bash
set -eu
cd "$(dirname "$0")"
study_python="${STUDY_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs tables
if [ "${1:-tables}" = full ]; then
    "$study_python" prepare_ridge.py
    bash collect.sh
    "$study_python" prepare.py
    g++ -O3 -std=c++17 -shared -fPIC rayrows.cpp -o rayrows.so
    g++ -O3 -std=c++17 -shared -fPIC splat.cpp -o splat.so
    "$study_python" images.py
    "$study_python" signals.py train val test
    "$study_python" fit.py
    "$study_python" evaluate.py val
    "$study_python" evaluate.py test
    "$study_python" rates.py
    "$study_python" rectify.py val
    "$study_python" rectify.py test
fi
"$study_python" aggregate.py rs rates
"$study_python" verify_study.py
"$study_python" quiet_damage.py
/usr/bin/python3 publish_study.py
"$study_python" bundle.py
