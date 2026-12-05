#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for manifest in registration.sha256 collector.sha256 scoring.sha256; do
    sha256sum --quiet -c "$manifest"
done
out="${1:-$(mktemp -d /tmp/sharpstep-camera-confirm.XXXXXXXX)}"
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
"$py" score.py clock --out "$out" --cpus "${SHARPSTEP_ANALYSIS_CPUS:-25,27,29,31}"
"$py" score.py cases --out "$out" --cpus "${SHARPSTEP_ANALYSIS_CPUS:-25,27,29,31}"
"$py" score.py summary --out "$out"
diff -qr scores-clock "$out/scores-clock"
diff -qr scores-live "$out/scores-live"
cmp results.json "$out/results.json"
