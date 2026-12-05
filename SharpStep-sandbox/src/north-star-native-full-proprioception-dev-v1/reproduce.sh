#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
out=${1:-$(mktemp -d)}
cpus=${AUDIT_CPUS:-23,25}
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
sha256sum --quiet -c scoring.sha256
sha256sum --quiet -c cases.sha256
"$py" collect_scores.py assignments --out "$out" --cpus "$cpus"
"$py" details.py --out "$out"
"$py" geometry_tracks.py --out "$out/static"
"$py" crosscheck_psnr.py --out "$out"
cmp psnr-crosscheck.json "$out/psnr-crosscheck.json"
cmp results.json "$out/results.json"
for f in scores/*.json coords/*.json static/*.json; do cmp "$f" "$out/$f"; done
