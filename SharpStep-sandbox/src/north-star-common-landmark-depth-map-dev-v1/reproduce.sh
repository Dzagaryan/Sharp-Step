#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
out="${1:-$(mktemp -d)}";mkdir -p "$out";out="$(realpath "$out")"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
sha256sum --quiet -c sources.sha256
g++ -O3 -march=native -fPIC -shared -ffp-contract=off -std=c++17 depth.cpp -o "$out/depth.so"
cmp "$out/depth.so" depth.so
for src in images repeat/images;do
  dir="canonical"
  if [[ "$src" == repeat/* ]];then dir="repeat";fi
  "$py" run.py "../north-star-common-landmark-optics-dev-v1/$src" "$out/$dir" "$out/$dir-timing" --cpus "${CPU_LIST:-23,25}"
  diff -qr "$out/$dir" scores
  "$py" aggregate.py "$out/$dir" "$out/$dir-results.json"
  cmp results.json "$out/$dir-results.json"
done
