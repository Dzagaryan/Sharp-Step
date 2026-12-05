#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
py="${PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
cores="${CPUS:-23,25,27,29}"
timing_cpu="${TIMING_CPU:-31}"
out="${1:-$(mktemp -d)}"
mkdir -p -- "$out"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for list in registration.sha256 implementation.sha256 sources.sha256; do sha256sum --quiet -c "$list"; done
root_dir=$PWD
"$py" bank.py "$out/raw" --cpus "$cores"
(cd "$out/raw" && sha256sum --quiet -c "$root_dir/raw-checksums.sha256")
"$py" evaluate.py "$out/raw" "$out/scores" --cpus "$cores"
"$py" summarize.py "$out/scores" "$out/results.json"
for f in scores/*.json; do cmp "$f" "$out/scores/$(basename "$f")"; done
cmp results.json "$out/results.json"
"$py" evaluate.py "$out/raw" "$out/timing" --timing --cpus "$timing_cpu"
"$py" summarize.py "$out/timing" "$out/timing.json" --timing
