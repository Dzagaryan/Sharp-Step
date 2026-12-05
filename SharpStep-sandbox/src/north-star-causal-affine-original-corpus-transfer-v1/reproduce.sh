#!/bin/bash
set -eu
cd "$(dirname "$0")"
p=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tmp=$(mktemp -d)
for f in registration evaluator sources; do sha256sum --quiet -c "$f.sha256"; done
for variant in canonical repeat; do
  "$p" run_corpus.py "$tmp/$variant" --cpus "${OPTICS_CPUS:-23,25,27,29}"
  "$p" summarize.py "$tmp/$variant" "$tmp/$variant.json"
  cmp results.json "$tmp/$variant.json"
  diff -qr canonical/scores "$tmp/$variant/scores"
done
"$p" bench.py "$tmp/timing.json" --cpu "${TIMING_CPU:-23}"
