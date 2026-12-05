#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
analysis_python="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
for frozen_file in registration.sha256 records-code.sha256 scoring.sha256 report-code.sha256; do
    sha256sum --quiet -c "$frozen_file"
done
"$analysis_python" statistics.py --fixture
replay_dir=$(mktemp -d)
trap 'rm -rf -- "$replay_dir"' EXIT
"$analysis_python" records.py --output "$replay_dir/routes"
"$analysis_python" statistics.py --routes "$replay_dir/routes" --output "$replay_dir/results.json"
diff -rq routes "$replay_dir/routes"
cmp results.json "$replay_dir/results.json"
sha256sum --quiet -c completed.sha256
printf '%s\n' 'Twelve routes, 96 video assignments, 144 applied intervention doses and all statistics verified.'
