#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
out="${1:-$(mktemp -d)}"
for x in registration scoring phase-update inputs completed; do sha256sum --quiet -c "$x.sha256"; done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/robotics/controlr-rsi-repro/venv/bin/python -B score.py "$out" --cpus "${OPTICS_CPUS:-23,25}"
diff -qr scores "$out"
