#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
out="${1:-$(mktemp -d)}"
py="${PYTHON_BIN:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for t in registration exploratory dependencies acquisitions actions completed; do sha256sum --quiet -c "$t.sha256"; done
mkdir -p -- "$out"
"$py" -B optics.py "$out/scores" "$out/images" --cpus "${OPTICS_CPUS:-0,2,4,6,8,10}"
"$py" -B aggregate.py "$out/scores" "$out/results.json"
"$py" -B specificity.py "$out/specificity.json"
diff -qr scores "$out/scores"
diff -qr images "$out/images"
cmp results.json "$out/results.json"
cmp specificity.json "$out/specificity.json"
