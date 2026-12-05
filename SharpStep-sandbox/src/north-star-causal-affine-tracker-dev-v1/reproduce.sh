#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
dir=$(mktemp -d)
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c operator.sha256
sha256sum --quiet -c evaluation.sha256
sha256sum --quiet -c sources.sha256
for variant in canon repeat; do
  bank=../north-star-common-landmark-optics-dev-v1
  if [ "$variant" = repeat ]; then bank="$bank/repeat"; fi
  "$p" measure.py "$bank/images" "$dir/$variant" "$dir/$variant-time" --cpu 23
  "$p" aggregate.py "$dir/$variant" "$dir/$variant.json"
  cmp results.json "$dir/$variant.json"
  diff -qr scores "$dir/$variant"
done
