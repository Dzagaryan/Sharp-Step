#!/usr/bin/env bash
set -eu
base=$(cd "$(dirname "$0")" && pwd)
cd "$base"
sha256sum --quiet --check registration.sha256
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/sharpstep-gs-phys-shard-0/cache XDG_CONFIG_HOME=/tmp/sharpstep-gs-phys-shard-0/config XDG_DATA_HOME=/tmp/sharpstep-gs-phys-shard-0/data XDG_STATE_HOME=/tmp/sharpstep-gs-phys-shard-0/state WARP_CACHE_PATH=/tmp/sharpstep-gs-phys-shard-0/warp
export SHARPSTEP_RENDER_CPUS=0,2,4,6,12,14 SHARPSTEP_FINISH_CPU=10 SHARPSTEP_PHOTON_TILE_MODE=parallel
export SHARPSTEP_PHOTON_READ_CPU=22 SHARPSTEP_PHOTON_SHOT_CPUS=16,17,18,19,20,21
while read -r clip mode arm; do
    sha256sum --quiet --check registration.sha256
    folder="cases/$clip-$mode-$arm"
    if test -f "$folder/vision/all-actor-applications.npz"; then continue; fi
    if test -f "$folder/failed-exit-code.txt"; then continue; fi
    mkdir -p "$folder"
    date -u --iso-8601=seconds > "$folder/start-utc.txt"
    cat /proc/loadavg > "$folder/load-before.txt"
    export SHARPSTEP_WARM_INPUT=$mode
    if taskset -c 8,9 /home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -B -u run_warm.py --design design.json --clip "$clip" --output "$folder" --capture "${arm%-*}" --restoration "${arm#*-}" --light 1000 --subframes 24 --grace-ms 3 > "$folder/run.log" 2>&1; then
        echo "Recorded $clip $mode $arm"
    else
        echo "$?" > "$folder/failed-exit-code.txt"
        echo "Failed $clip $mode $arm; see $folder/run.log"
        exit 1
    fi
    cat /proc/loadavg > "$folder/load-after.txt"
    date -u --iso-8601=seconds > "$folder/end-utc.txt"
done < <(python3 -c 'import json;print("\n".join(" ".join(r) for r in json.load(open("design.json"))["order"]))')
