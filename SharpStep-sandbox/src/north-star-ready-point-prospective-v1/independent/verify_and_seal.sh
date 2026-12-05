#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test -s ../assignments-station-released.txt
test "$(find ../scores -maxdepth 1 -name '*.json' | wc -l)" = 14
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
taskset -c 31 "$py" check.py results.json
taskset -c 31 "$py" check.py repeated.json
cmp results.json repeated.json
taskset -c 31 "$py" describe.py
taskset -c 31 sha256sum ../design.json ../cases/*/{events.json,assigned-ray-witness.json,physical-target.npz,vision/frames.npz,vision/motor-rgb.npz,physics/trajectory.npz} ../scores/*.json > inputs.sha256
sha256sum --quiet -c registration.sha256
sha256sum registration.sha256 inputs.sha256 describe.py verify_and_seal.sh results.json repeated.json summary.json README.md > completed.sha256
sha256sum --quiet -c completed.sha256
sha256sum completed.sha256
