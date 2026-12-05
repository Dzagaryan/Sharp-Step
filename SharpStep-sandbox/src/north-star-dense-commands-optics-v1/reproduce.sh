#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c analysis.sha256
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c sources.sha256
sha256sum --quiet -c oracle-registration.sha256
sha256sum --quiet -c contact-registration.sha256
sha256sum --quiet -c state-registration.sha256
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
out="${1:-$(mktemp -d /tmp/sharpstep-dense-optics.XXXXXXXX)}"
cpus="${SHARPSTEP_OPTICS_CPUS:-26,28}"
mkdir -p "$out/scores"
taskset -c "$cpus" "$py" optics.py calibration --workers 2 --output "$out/scores"
for case in scores/dense-*.json; do
    key=$(basename "$case" .json)
    taskset -c "$cpus" "$py" optics.py "$key" --workers 2 --output "$out/scores"
    cmp "$case" "$out/scores/$key.json"
done
cmp scores/calibration.json "$out/scores/calibration.json"
taskset -c "$cpus" "$py" summary.py --source "$out/scores" --dest "$out"
cmp results.json "$out/results.json"
cmp per-window.csv "$out/per-window.csv"
cmp per-frame-schedules.csv "$out/per-frame-schedules.csv"
cp oracle.py sensitivity.py report.py summary.py "$out/"
for analysis in oracle.py sensitivity.py report.py; do
    taskset -c "$cpus" "$py" "$out/$analysis"
done
for artifact in oracle.json oracle-windows.csv ORACLE.md contact-sensitivity.json README.md; do
    cmp "$artifact" "$out/$artifact"
done
