#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
out="${1:-$(mktemp -d)}"
py="${PYTHON_BIN:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for x in registration implementation inputs scoring completed; do sha256sum --quiet -c "$x.sha256"; done
mkdir -p -- "$out"
"$py" -B imaging.py calibrate
"$py" -B imaging.py all --out "$out/images" --cpus "${OPTICS_CPUS:-0,2,4,6,8,10,12,14,16}"
"$py" -B measure.py "$out/images" "$out/scores" --cpus "${OPTICS_CPUS:-0,2,4,6,8,10,12,14,16}"
"$py" -B aggregate.py "$out/scores" "$out/results.json"
diff -qr images "$out/images"
diff -qr scores "$out/scores"
cmp results.json "$out/results.json"
