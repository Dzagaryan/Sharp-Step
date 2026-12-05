#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for manifest in registration.sha256 inference.sha256 scoring.sha256 parity-registration.sha256 dependencies.sha256; do
    sha256sum --quiet -c "$manifest"
done
out="${1:-$(mktemp -d /tmp/sharpstep-deepblind.XXXXXXXX)}"
mkdir -p "$out"
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
cpu="${SHARPSTEP_DEEPBLIND_CPU:-24}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
nice -n 5 taskset -c "$cpu" "$py" infer.py --out "$out/outputs"
nice -n 5 taskset -c "$cpu" "$py" score.py --out "$out"
nice -n 5 taskset -c "$cpu" "$py" check.py --out "$out"
./parity.sh "$out"
nice -n 5 taskset -c "$cpu" "$py" report.py --out "$out"
cmp checks.json "$out/checks.json"
cmp parity.json "$out/parity.json"
cmp routes.csv "$out/routes.csv"
