#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin="${PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
cores="${CPUS:-23,25,27,29}"
output="${1:-$(mktemp -d)}"
mkdir -p -- "$output"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
sha256sum --quiet -c sources.sha256
"$python_bin" score.py --cpus "$cores" --out "$output/scores"
"$python_bin" summarize.py --scores "$output/scores" --out "$output/results.json"
"$python_bin" independent.py --scores "$output/scores" --out "$output/independent.json"
for canonical in scores/*.json
do
    cmp "$canonical" "$output/scores/$(basename "$canonical")"
done
cmp results.json "$output/results.json"
cmp independent.json "$output/independent.json"
