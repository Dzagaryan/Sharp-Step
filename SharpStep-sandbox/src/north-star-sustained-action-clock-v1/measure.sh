#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root"
sha256sum --quiet -c registration.sha256
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/sharpstep-gs-phys-shard-0/cache XDG_CONFIG_HOME=/tmp/sharpstep-gs-phys-shard-0/config XDG_DATA_HOME=/tmp/sharpstep-gs-phys-shard-0/data XDG_STATE_HOME=/tmp/sharpstep-gs-phys-shard-0/state WARP_CACHE_PATH=/tmp/sharpstep-gs-phys-shard-0/warp
while read -r clip probe dose; do
    folder="cases/$clip-$probe-$dose"
    if test -f "$folder/pilot.json"; then continue; fi
    mkdir -p "$folder"
    date -u --iso-8601=seconds > "$folder/start-utc.txt"
    taskset -c "${PILOT_CPUS:-26,27}" /home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -B -u pilot.py --clip "$clip" --probe "$probe" --dose "$dose" > "$folder/run.log" 2>&1
    date -u --iso-8601=seconds > "$folder/end-utc.txt"
    echo "Recorded $clip $probe $dose"
done < <(python3 -c 'import json;print("\n".join(" ".join(map(str,row)) for row in json.load(open("design.json"))["order"]))')
