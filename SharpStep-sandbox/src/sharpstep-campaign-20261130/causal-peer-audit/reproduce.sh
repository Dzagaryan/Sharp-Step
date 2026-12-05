#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
runner="${SHARPSTEP_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for phase in dev transfer fresh; do
    "$runner" landmarks.py "$phase"
done
for phase in transfer fresh; do
    "$runner" anchors.py "$phase"
done
for script in randomization response_time ensemble diagnostics; do
    "$runner" "$script.py"
done
"$runner" pointing.py fit
"$runner" pointing.py score_old
"$runner" motor.py old
"$runner" action.py old
"$runner" effort.py old
"$runner" ablate.py data_train
"$runner" ablate.py fit
"$runner" ablate.py data_old
"$runner" ablate.py old
MPLCONFIGDIR=/tmp/sharpstep-audit-figure "$runner" figure.py
if [[ -f ../pointing-model/optimized/results.json ]]; then
    "$runner" when_closed.py
    "$runner" pointing.py score_optimized
    "$runner" motor.py optimized
    "$runner" action.py optimized
    "$runner" effort.py optimized
    "$runner" ablate.py data_optimized
    "$runner" ablate.py optimized
fi
