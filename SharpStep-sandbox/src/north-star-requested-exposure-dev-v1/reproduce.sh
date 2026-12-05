#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for bundle in registration.sha256 horizon-registration.sha256 optical-implementation.sha256 scoring.sha256 repeat-registration.sha256 inputs.sha256; do
    sha256sum --quiet -c "$bundle"
done
source_dir=../north-star-dense-commands-optics-v1
(cd "$source_dir" && sha256sum --quiet -c sources.sha256 && sha256sum --quiet -c scores.sha256 && sha256sum --quiet -c inputs.sha256)
out="${1:-$(mktemp -d /tmp/sharpstep-dense-exposure.XXXXXXXX)}"
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
cpu="${SHARPSTEP_OPTICS_CPU:-25}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 10 taskset -c "$cpu" "$py" exposure.py --out "$out/scores"
taskset -c "$cpu" "$py" evaluate.py --out "$out"
taskset -c "$cpu" "$py" report.py --out "$out"
taskset -c "$cpu" "$py" verify.py --out "$out"
for product in paired-commands.csv verification.json results.json per-window.csv per-frame.csv scores/*.json; do
    cmp "$product" "$out/$product"
done
