#!/bin/bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
for scene in wave uneven;do
    modes=(Photon Phase)
    if [ "$scene" = uneven ];then modes=(Phase Photon);fi
    out="$here/new-$scene"
    mkdir -p "$out"
    for m in "${modes[@]}";do
        test ! -f "$out/$m/vision/integration.json"
        date -u -Ins > "$out/$m.start"
        cat /proc/loadavg >> "$out/$m.start"
        taskset -c 10 bash "$root/control_gs/run_single_sim.sh" "$here/phase_native.py" --mode "$m" --output "$out/$m" --design "$here/design-$scene.json" > "$out/$m.log" 2>&1
        date -u -Ins >> "$out/$m.start"
    done
done
