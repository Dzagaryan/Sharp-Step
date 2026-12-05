#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
cd "$here/.."
sha256sum -c compact-live/protocol.sha256
while read -r route mode; do
    out="$here/runs/$route/$mode"
    if test -f "$out/vision/resource.json"; then continue; fi
    mkdir -p "$out"
    date -u -Ins > "$out/start.time"
    cat /proc/loadavg >> "$out/start.time"
    taskset -c 2 bash "$root/control_gs/run_single_sim.sh" "$here/live.py" --mode "$mode" --clip "$route" --output "$out" > "$out/console.log" 2>&1
    date -u -Ins >> "$out/start.time"
done < "$here/order.tsv"
