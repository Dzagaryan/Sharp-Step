#!/bin/bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
for mode in "$@"; do
    test ! -f "$here/$mode/vision/integration.json"
    taskset -c 10,12,14 bash "$root/control_gs/run_single_sim.sh" "$here/live.py" --mode "$mode" --output "$here/$mode" > "$here/$mode.log" 2>&1
done
