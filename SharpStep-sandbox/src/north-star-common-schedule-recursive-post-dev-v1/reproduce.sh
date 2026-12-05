#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
out="${1:-$(mktemp -d)}";mkdir -p "$out";out="$(realpath "$out")"
for m in registration prefix-code evaluation-code sources;do sha256sum --quiet -c "$m.sha256"; done
for b in images repeat/images; do
  tag=canonical
  if [[ "$b" == repeat/* ]];then tag=second;fi
  bank="../north-star-common-landmark-optics-dev-v1/$b"
  "$py" render_prefix.py "$out/$tag-pfx" "$bank" --cpus "${CPU_LIST:-23,25}"
  diff -qr prefixes "$out/$tag-pfx"
  "$py" evaluate.py "$out/$tag-pfx" "$bank" "$out/$tag" "$out/$tag-timing" --cpu "${CPU_REPEAT:-25}"
  diff -qr scores "$out/$tag"
  "$py" aggregate.py "$out/$tag" "$out/$tag-results.json"
  cmp results.json "$out/$tag-results.json"
done
