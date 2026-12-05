#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
out="${1:-$(mktemp -d)}"
py="${PYTHON_BIN:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cpus="${OPTICS_CPUS:-2,4,6,12,14,16,18}"
for m in registration geometry inputs outputs completed; do sha256sum --quiet -c "$m.sha256"; done
mkdir -p -- "$out"
"$py" -B render_geometry.py "$out/natural" --cpus "$cpus"
cmp natural/placements.json "$out/natural/placements.json"
"$py" -B centers.py "$out/board" "$out/natural/placements.json" --cpus "$cpus"
"$py" -B images.py "$out/output" explicit --cpus "$cpus"
"$py" -B metrics.py "$out/output" "$out" "$out/scores" "$out/results.json" --cpus "$cpus"
diff -qr scores "$out/scores"
diff -qr output "$out/output"
cmp results.json "$out/results.json"
