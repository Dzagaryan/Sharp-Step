#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
sha256sum -c registration.sha256
sha256sum -c diagnostics.sha256
sha256sum -c model.sha256
sha256sum -c sources.sha256
out=${1:-$(mktemp -d)}
mkdir -p "$out/repeat/scores" "$out/repeat/candidate-scores"
bash run_phase.sh headroom "$out/scores"
"$py" aggregate.py "$out/scores" clean8 "$out/headroom.json"
cmp headroom.json "$out/headroom.json"
bash run_phase.sh candidate "$out/candidate-scores"
"$py" aggregate.py "$out/candidate-scores" spatial "$out/results.json"
cmp results.json "$out/results.json"
taskset -c 23 "$py" timing.py --out "$out"
taskset -c 27 "$py" headroom.py light-switch-01 right F8 stop --out "$out/repeat/scores"
taskset -c 27 "$py" candidate.py light-switch-01 right F8 stop --out "$out/repeat/candidate-scores"
taskset -c 25 "$py" verify.py --out "$out"
cmp checks.json "$out/checks.json"
