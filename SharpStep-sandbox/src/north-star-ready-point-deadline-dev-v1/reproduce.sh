#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
p=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
tmp=$(mktemp -d)
for m in registration implementation dependencies evaluation physical; do sha256sum --quiet -c "$m.sha256"; done
for name in canonical repeat; do
 "$p" -B audit.py "$tmp/$name" --cpus "${ANALYSIS_CPUS:-23,25}"
 "$p" -B summary.py "$tmp/$name" "$tmp/$name.json"
 diff -qr scores "$tmp/$name"
 cmp results.json "$tmp/$name.json"
done
