#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test "$#" = 1
dir=$(realpath -m "$1")
[[ "$dir" != "$PWD" ]]
mkdir -p "$dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
for s in registration implementation inputs; do sha256sum --quiet -c "$s.sha256"; done
for item in 01:23 12:25; do
  r=${item%:*}; c=${item#*:}
  taskset -c "$c" "$py" physical.py "fusion-confirm-$r" "$dir/physical-$r.json" &
done
fail=0
for j in $(jobs -p); do wait "$j" || fail=1; done
test "$fail" -eq 0
taskset -c 29 "$py" statistical.py "$dir/aggregation.json" --owner ../results.json
for f in physical-01.json physical-12.json aggregation.json; do cmp "$f" "$dir/$f"; done
