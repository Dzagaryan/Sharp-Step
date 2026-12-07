#!/usr/bin/env bash
set -euo pipefail

sandbox_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
workspace=$(cd -- "$sandbox_dir/../.." && pwd -P)
python_bin=${PYTHON_BIN:-python3}
motion=IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/humanoid_amp/motions/humanoid_walk.npz

cd -- "$workspace"
mkdir -p -- "$sandbox_dir/runs"
run_parent=$(mktemp -d "$sandbox_dir/runs/amp.XXXXXXXX")
run_dir="$run_parent/result"

"$python_bin" -B projects/SharpStep/convert_amp_motion.py "$motion" "$run_dir" --frame_stride 2
"$python_bin" -B projects/SharpStep/baseline.py "$run_dir/walk.jsonl" \
    --horizons-ms 33.333333333333336 66.66666666666667 100 > "$run_dir/baseline.json"
printf 'Results: %s\n' "$run_dir"
