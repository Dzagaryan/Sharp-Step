#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
while [[ $(find deep -name '*.json' | wc -l) -lt 36 ]]; do sleep 1; done
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
"$py" scoring.py scores --deep --cpu 23
"$py" scoring.py repeat-scores --deep --rerendered --cpu 25
taskset -c 23 "$py" aggregate.py scores results.json
taskset -c 25 "$py" aggregate.py repeat-scores repeat-results.json
cmp results.json repeat-results.json
diff -qr scores repeat-scores
while [[ $(find deep-repeat -name '*.json' | wc -l) -lt 36 ]]; do sleep 1; done
taskset -c 25 "$py" check.py
python3 report.py
