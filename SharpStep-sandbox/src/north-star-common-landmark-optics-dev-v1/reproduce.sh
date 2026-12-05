#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
out="${1:-$(mktemp -d)}"
py="${PYTHON_BIN:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for manifest in registration placement rendering inputs images completed; do sha256sum --quiet -c "$manifest.sha256"; done
mkdir -p -- "$out"
"$py" -B - "$out" <<'PY'
from pathlib import Path
import sys
from placement import run,FRUSTA,write
write(Path(sys.argv[1])/'placements.json',{k:run(k) for k in sorted(FRUSTA)})
PY
cmp placements.json "$out/placements.json"
"$py" -B scene.py "$out/images" --cpus "${OPTICS_CPUS:-0,2,4,6,8,10,12,14,16}"
"$py" -B score_board.py "$out/images" "$out/results.json"
diff -qr images "$out/images"
cmp results.json "$out/results.json"
