#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
out="${1:-$(mktemp -d)}"
mkdir -p "$out"
sha256sum --quiet -c registration.sha256
"$py" measure.py --output "$out/ambiguity.json"
"$py" measure.py --render --output "$out/geometry.json"
"$py" prefix.py --output "$out/prefix.json"
"$py" noise_observer.py --output "$out/noise.json"
"$py" substep.py --output "$out/substep.json"
for name in ambiguity geometry prefix noise substep; do cmp "$name.json" "$out/$name.json"; done
