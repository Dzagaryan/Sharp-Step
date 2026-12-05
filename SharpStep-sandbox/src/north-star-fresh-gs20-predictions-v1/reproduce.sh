#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c completed.sha256
dir=$(mktemp -d /tmp/sharpstep-gs20-prefixes-XXXXXX)
trap 'rm -rf -- "$dir"' EXIT
cpu=${SHARPSTEP_PREDICT_CPU:-23}
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
nice -n 15 taskset -c "$cpu" env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -B build.py --destination "$dir"
cmp history-proof.json "$dir/history-proof.json"
for fn in predictions/*.npz history/*.npz; do cmp "$fn" "$dir/$fn"; done
echo 'Четыре эквивалентных пакетам исходника прогноза и все усечённые истории воспроизведены побайтно.'
