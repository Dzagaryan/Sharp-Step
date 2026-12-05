#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
sha256sum --quiet -c completed.sha256
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
sha256sum --quiet -c inputs.sha256
(cd ../north-star-dense-commands-optics-v1 && sha256sum --quiet -c sources.sha256)
tmp_result=$(mktemp)
trap 'rm -f -- "$tmp_result"' EXIT
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/robotics/controlr-rsi-repro/venv/bin/python -B experiment.py "$tmp_result"
cmp "$tmp_result" results.json
cmp results.json repeat.json
