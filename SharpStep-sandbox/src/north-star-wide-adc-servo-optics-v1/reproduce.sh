#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
out=${1:-$(mktemp -d)}
mkdir -p "$out/pairs"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c code.sha256
sha256sum --quiet -c inputs.sha256
taskset -c "${AUDIT_CPU:-24}" "$py" score_tracks.py anticipate-01 S --history --output "$out/history.json"
for f in pairs/*.json; do
  pair=$(basename "$f" .json)
  arm=${pair##*-}
  route=${pair%-S8-*}
  taskset -c "${AUDIT_CPU:-24}" "$py" score_tracks.py "$route" S8 "$arm" --output "$out/$f"
  cmp "$f" "$out/$f"
done
taskset -c "${AUDIT_CPU:-24}" "$py" report.py --out "$out"
cmp history.json "$out/history.json"
cmp README.md "$out/README.md"
