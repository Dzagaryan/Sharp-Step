#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src="$PWD"
for hashes in registration.sha256 training.sha256 predictions-code.sha256 prefix-code.sha256 optical-code.sha256 analysis.sha256 frozen.sha256 models.sha256 predictions.sha256; do sha256sum --quiet -c "$hashes"; done
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# A temporary sibling symlink tree makes all exported script-relative archive references identical.
work=$(mktemp -d /tmp/sharpstep-joint-repeat.XXXXXXXX)
out="$work/runs/north-star-continuous-joint-optics-dev-v1"
mkdir -p "$out"
cp model.py predict.py optical_test.py audit_inputs.py evaluate.py verify_transport.py "$out/"
for d in "$src"/../*; do
    [ "$(basename "$d")" = "$(basename "$out")" ] || ln -s "$d" "$work/runs/$(basename "$d")"
done
for d in "$src"/../../*; do
    [ "$(basename "$d")" = runs ] || ln -s "$d" "$work/$(basename "$d")"
done
(cd "$out" && taskset -c 25 "$py" model.py && taskset -c 25 "$py" predict.py && taskset -c 25 "$py" audit_inputs.py && taskset -c 25 "$py" verify_transport.py)
taskset -c 24 "$py" "$out/optical_test.py" --lane 0 & p0=$!
taskset -c 25 "$py" "$out/optical_test.py" --lane 1 & p1=$!
wait "$p0"
wait "$p1"
taskset -c 25 "$py" "$out/evaluate.py"
for item in results.json decisions.csv motion-mse.csv optical-windows.csv prefix-proof.json; do cmp "$item" "$out/$item"; done
