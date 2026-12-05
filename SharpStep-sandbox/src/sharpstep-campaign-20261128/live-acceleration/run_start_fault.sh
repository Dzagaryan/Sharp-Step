#!/bin/bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
round="$1";shift
mkdir -p "$here/$round"
for mode in "$@";do
    test ! -f "$here/$round/$mode/vision/integration.json"
    date -u -Ins > "$here/$round/$mode.start"
    cat /proc/loadavg >> "$here/$round/$mode.start"
    taskset -c 10 bash "$root/control_gs/run_single_sim.sh" "$here/inject_start_failure.py" --mode "$mode" --output "$here/$round/$mode" > "$here/$round/$mode.log" 2>&1
    date -u -Ins >> "$here/$round/$mode.start"
done
