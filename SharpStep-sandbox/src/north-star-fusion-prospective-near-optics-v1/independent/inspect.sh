#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(find ../scores -name '*.json' | wc -l) -eq 13 ]]
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
for tuple in 01:23 12:25; do
  route=${tuple%:*}
  cpu=${tuple#*:}
  taskset -c "$cpu" "$py" physical.py "fusion-confirm-$route" "physical-$route.json" >"physical-$route.log" 2>&1 &
done
waitid=0
for j in $(jobs -p); do wait "$j" || waitid=1; done
test "$waitid" -eq 0
