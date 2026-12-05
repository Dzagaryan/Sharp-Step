#!/bin/bash
set -eu
cd "$(dirname "$0")"
p=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tmp=$(mktemp -d)
src=../north-star-shutter-schedule-transfer-v1
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c evaluator.sha256
sha256sum --quiet -c sources.sha256
for variable in canonical repeat; do
  if [ "$variable" = repeat ]; then input="$src/repeat"; else input="$src"; fi
  "$p" transfer.py "$input" "$tmp/$variable" --cpus "${OPTICS_CPUS:-23,25,27,29}"
  "$p" aggregate.py "$tmp/$variable" "$tmp/$variable.json"
  diff -qr "$tmp/$variable/scores" canonical/scores
  cmp "$tmp/$variable.json" results.json
done
"$p" bench.py "$tmp/timing.json" --cpu "${TIMING_CPU:-23}"
