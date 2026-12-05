#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
out=${1:-$(mktemp -d /tmp/ss-reacquire-bound.XXXXXXXX)}
mkdir -p "$out"
sha256sum --quiet -c implementation.sha256
sha256sum --quiet -c registration.sha256
"$py" run.py --out "$out/scores" --cpus 0,2,4,6
"$py" diagnostic.py --out "$out" --scores "$out/scores" --cpus 0,2,4,6
diff -qr scores "$out/scores"
cmp diagnostic.json "$out/diagnostic.json"
