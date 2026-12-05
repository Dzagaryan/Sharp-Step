#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
out="${1:-$(mktemp -d)}"
py="${PYTHON_BIN:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for m in registration outputs completed; do sha256sum --quiet -c "$m.sha256"; done
mkdir -p -- "$out"
"$py" -B track.py "$out/scores" reference --cpus "${OPTICS_CPUS:-14,16,18}"
"$py" -B capacity.py "$out/scores" "$out/results.json"
diff -qr scores "$out/scores"
cmp results.json "$out/results.json"
