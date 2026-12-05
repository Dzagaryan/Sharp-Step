#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
output="${1:-$(mktemp -d)}"
python_bin="${PYTHON_BIN:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c completed.sha256
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
sha256sum --quiet -c scores.sha256
mkdir -p -- "$output"
"$python_bin" -B evaluate.py "$output/scores" --cpus "${OPTICS_CPUS:-27,29}"
diff -qr scores "$output/scores"
"$python_bin" -B summarize.py "$output/scores" "$output/results.json"
cmp results.json "$output/results.json"
"$python_bin" -B timing.py "$output/scores" "$output/timing.json" --cpu "${TIMING_CPU:-31}"
