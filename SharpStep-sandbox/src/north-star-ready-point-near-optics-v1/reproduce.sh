#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=$(realpath -m "${1:?Pass a fresh output directory}")
mkdir "$dest"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c inputs.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-python}
"$py" measure.py "$dest/scores" --jobs 2
diff -qr scores "$dest/scores"
"$py" summarize.py "$dest/scores" "$dest/results.json"
cmp "$dest/results.json" results.json
