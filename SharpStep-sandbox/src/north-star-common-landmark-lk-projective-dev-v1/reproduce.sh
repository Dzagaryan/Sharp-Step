#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
out="${1:-$(mktemp -d)}";mkdir -p "$out";out="$(realpath "$out")"
for m in registration implementation sources;do sha256sum --quiet -c "$m.sha256";done
g++ -O3 -std=c++17 -fPIC -shared -ffp-contract=off plane.cpp -o "$out/plane.so"
cmp plane.so "$out/plane.so"
for stage in images repeat/images;do
 tag=primary
 if [[ "$stage" == repeat/* ]];then tag=repeat;fi
 "$py" audit.py "../north-star-common-landmark-optics-dev-v1/$stage" "$out/$tag" --cpus "${CPU_LIST:-23,25}"
 diff -qr scores "$out/$tag"
 "$py" aggregate.py "$out/$tag" "$out/$tag-results.json"
 cmp results.json "$out/$tag-results.json"
done
