#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")" && pwd)
cd "$root"
exec 9>"$root/acquisition.lock"
flock -n 9 || { echo "Acquisition already active"; exit 1; }
sha256sum --quiet -c registration.sha256
if [[ "${1:-}" != "--station-released-by-coordinator" ]]; then
    until taskset -c 24,25 python3 -B station.py; do sleep 30; done
else
    taskset -c 24,25 python3 -B station.py || true
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/sharpstep-gs-phys-shard-0/cache XDG_CONFIG_HOME=/tmp/sharpstep-gs-phys-shard-0/config XDG_DATA_HOME=/tmp/sharpstep-gs-phys-shard-0/data XDG_STATE_HOME=/tmp/sharpstep-gs-phys-shard-0/state WARP_CACHE_PATH=/tmp/sharpstep-gs-phys-shard-0/warp
export SHARPSTEP_RENDER_CPUS=0,2,4,6,12,14 SHARPSTEP_FINISH_CPU=10 SHARPSTEP_PHOTON_TILE_MODE=parallel
export SHARPSTEP_PHOTON_READ_CPU=22 SHARPSTEP_PHOTON_SHOT_CPUS=16,17,18,19,20,21
while read -r clip arm; do
    folder="cases/$clip-$arm"
    if test -f "$folder/load-after.txt"; then continue; fi
    if test -f "$folder/start-utc.txt"; then
        if ! test -f "$folder/vision/all-actor-applications.npz"; then echo "interrupted" > "$folder/failed-exit-code.txt"; fi
        cat /proc/loadavg > "$folder/load-after.txt"
        continue
    fi
    mkdir -p "$folder"
    date -u --iso-8601=seconds > "$folder/start-utc.txt"
    cat /proc/loadavg > "$folder/load-before.txt"
    lower=${arm,,}
    if taskset -c 8,9 /home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -B -u run_case.py --design design.json --clip "$clip" --output "$folder" --capture "motion_$lower" --restoration "photon_$lower" --light 1000 --subframes 24 --grace-ms 3 > "$folder/run.log" 2>&1; then
        echo "Recorded $clip $arm"
    else
        echo "$?" > "$folder/failed-exit-code.txt"
        echo "Failed $clip $arm"
    fi
    cat /proc/loadavg > "$folder/load-after.txt"
done < <(python3 -c 'import json;print("\n".join(" ".join(p) for p in json.load(open("design.json"))["order"]))')
