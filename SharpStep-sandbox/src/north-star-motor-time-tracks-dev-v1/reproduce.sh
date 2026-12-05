#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin="${PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
fit_python="${FIT_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
out="${1:-$(mktemp -d)}"
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/sharpstep-mpl}"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c fusion-registration.sha256
sha256sum --quiet -c sources.sha256
"$fit_python" motion_at_motor.py --out "$out"
cmp model.npz "$out/model.npz"
"$fit_python" fuse_motion.py --weights "$out/model.npz" --output "$out/fusion.json"
cmp fusion.json "$out/fusion.json"
"$python_bin" score.py --out "$out/scores" --weights "$out/model.npz"
"$python_bin" score.py --out "$out/fusion-scores" --weights "$out/model.npz" --fusion "$out/fusion.json"
"$fit_python" summarize.py --scores "$out/scores" --output "$out/results.json"
"$fit_python" summarize.py --scores "$out/fusion-scores" --output "$out/fusion-results.json"
"$fit_python" verify.py --path "$out" --output "$out/verified.json"
for file in results.json fusion-results.json verified.json training.json; do cmp "$file" "$out/$file"; done
for file in scores/*.json fusion-scores/*.json; do cmp "$file" "$out/$file"; done
