#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
out="${1:-$(mktemp -d)}"
py="${PYTHON_BIN:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for manifest in completed registration implementation near-registration scoring recordings; do
    sha256sum --quiet -c "$manifest.sha256"
done
mkdir -p -- "$out"
"$py" -B collect_scores.py assignments --out "$out" --cpus "${AUDIT_CPUS:-14,16,18,20}"
"$py" -B summarize.py "$out"
"$py" -B near.py "$out/near" --cpus "${NEAR_CPUS:-23,25,27,29}"
diff -qr scores "$out/scores"
diff -qr near "$out/near"
cmp results.json "$out/results.json"
