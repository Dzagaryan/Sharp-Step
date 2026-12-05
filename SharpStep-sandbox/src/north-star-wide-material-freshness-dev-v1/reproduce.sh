#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT
sha256sum --quiet -c registration.sha256
taskset -c 30 "$py" -B calibrate.py > "$tmpdir/calibration.json"
cmp calibration.json "$tmpdir/calibration.json"
taskset -c 30 "$py" -B audit.py --require-all > "$tmpdir/results.json"
cmp results.json "$tmpdir/results.json"
taskset -c 30 "$py" -B report.py > "$tmpdir/README.md"
cmp README.md "$tmpdir/README.md"
sha256sum --quiet -c completed.sha256
echo "Проверены 12 прежних нейтральных архивов, 24 назначения и 12 физических пар."
