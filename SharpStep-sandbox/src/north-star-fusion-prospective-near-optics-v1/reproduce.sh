#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=$(realpath -m "${1:?Pass a fresh output directory}")
mkdir "$dest"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c assignments.sha256
sha256sum --quiet -c evaluator.sha256
sha256sum --quiet -c inputs.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-python}
"$py" collect.py "$dest/scores" --jobs 3
diff -qr scores "$dest/scores"
"$py" aggregate.py "$dest/scores" "$dest/results.json"
cmp "$dest/results.json" results.json
