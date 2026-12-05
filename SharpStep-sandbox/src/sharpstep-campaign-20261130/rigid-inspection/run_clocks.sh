#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for mode in visual72 gyro72 plan; do
    mkdir -p "clock/$mode"
    if [[ -s "clock/$mode/vision/wall.json" ]]; then continue; fi
    taskset -c 24,25 bash ../../../control_gs/run_single_sim.sh "$PWD/timing_probe.py" "$mode" > "clock/$mode/sim.log" 2>&1
    test -s "clock/$mode/vision/wall.json"
done
../../../cache/jeplo-venv/bin/python clock_summary.py
