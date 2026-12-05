#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
out=${1:-$(mktemp -d)}
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c inputs.sha256
"$py" run.py --out "$out"
"$py" run.py --alternate --out "$out/second"
for file in models.json predictions.json results.json; do
    cmp "$file" "$out/$file"
    cmp "$file" "$out/second/$file"
done
