#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
out=${1:-$(mktemp -d)}
mkdir -p "$out"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c scorer.sha256
"$py" input_manifest.py > "$out/inputs.json"
cmp inputs.json "$out/inputs.json"
for cohort in dev confirm; do 
    "$py" score.py "$cohort" "$out/$cohort.json"
    "$py" score.py "$cohort" "$out/$cohort-repeat.json" --alternate
    cmp "$cohort.json" "$out/$cohort.json"
    cmp "$cohort-repeat.json" "$out/$cohort-repeat.json"
done
