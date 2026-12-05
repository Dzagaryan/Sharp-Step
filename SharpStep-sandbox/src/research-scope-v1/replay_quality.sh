#!/usr/bin/env bash
# Rebuild the registered result using the recorded Isaac 5.1 trajectories from this study.
set -euo pipefail
report_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
workspace_dir="$(cd -- "$report_dir/../../../.." && pwd)"
analysis_python="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
plot_python="${SHARPSTEP_PLOT_PYTHON:-$report_dir/../../cache/jeplo-venv/bin/python}"
result_dir="${1:-$report_dir/fork_confirmation_quality}"
cd -- "$workspace_dir"
sha256sum --quiet -c "$report_dir/freeze.sha256"
sha256sum --quiet -c "$report_dir/mechanism_freeze.sha256"
"$analysis_python" -B "$report_dir/verify_recordings.py" --folder "$report_dir"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
# Use workspace-relative inputs, also used in the original registered run.
study=projects/SharpStep-sandbox/runs/research-scope-v1
"$analysis_python" -B "$study/fork_series.py" --design "$study/fork_quality_eligible.json" \
    --recordings "$study/fork_confirmation_recordings" --output "$result_dir"
"$analysis_python" -B "$study/fork_mechanism.py" \
    "$result_dir/summary.json" "$result_dir/mechanism.json"
MPLCONFIGDIR="${TMPDIR:-/tmp}/sharpstep-retro-mpl" "$plot_python" -B "$study/plot_fork_result.py" \
    "$result_dir/summary.json" "$result_dir/quality-intervals.png"
