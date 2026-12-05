#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
out="${1:-$(mktemp -d /tmp/sharpstep-chroma-verify.XXXXXXXX)}"
for f in registration collector scoring presentation; do sha256sum --quiet -c "$f.sha256"; done
"$py" score_fixed.py cases --cpus "${SHARPSTEP_ANALYSIS_CPUS:-0,2,4,6}" --out "$out"
"$py" score_fixed.py summary --out "$out"
"$py" doses.py --out "$out"
"$py" confirmation.py --out "$out"
diff -qr scores "$out/scores"
for stem in results doses confirmation; do cmp "$stem.json" "$out/$stem.json"; done
