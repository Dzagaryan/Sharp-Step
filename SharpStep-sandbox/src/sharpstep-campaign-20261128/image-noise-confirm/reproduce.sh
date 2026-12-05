#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c optics.sha256
sha256sum --quiet -c supplemental.sha256
mkdir -p scores
if ! "$py" -B physics.py; then
    test -f logs/34.log
    test "$(find motion -name '*.json' | wc -l)" -eq 44
    test ! -f motion/34.json
fi
sha256sum --quiet -c censoring.sha256
sha256sum --quiet -c observed.sha256
"$py" -B recover_motion.py
"$py" -B -u observed.py optics
taskset -c 2,4,6,8 "$py" -B observed.py published 0 &
first_pid=$!
taskset -c 20,21,22,23 "$py" -B observed.py published 1 &
second_pid=$!
wait "$first_pid"
wait "$second_pid"
"$py" -B observed.py published prefix
"$py" -B observed.py summarize
