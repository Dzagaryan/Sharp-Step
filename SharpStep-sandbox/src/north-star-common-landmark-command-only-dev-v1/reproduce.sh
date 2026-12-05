#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
out="${1:-$(mktemp -d)}"
mkdir -p "$out"
out="$(realpath "$out")"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
sha256sum --quiet -c sources.sha256
"$py" assess.py ../north-star-common-landmark-optics-dev-v1/images "$out/scores" "$out/times" --cpus "${CPU_LIST:-23,25}"
diff -qr "$out/scores" scores
"$py" assess.py ../north-star-common-landmark-optics-dev-v1/repeat/images "$out/repeat" "$out/repeat-times" --cpus "${CPU_REPEAT:-25}" --independent
diff -qr "$out/repeat" scores
"$py" summarize.py "$out/repeat" "$out/results.json"
cmp "$out/results.json" results.json
