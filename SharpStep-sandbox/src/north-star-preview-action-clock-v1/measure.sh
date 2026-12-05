#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
exec 9>acquisition.lock
flock -n 9
sha256sum --quiet -c registration.sha256
test "$(find ../north-star-slot-shutter-dev-v1/cases-v2 -mindepth 2 -maxdepth 2 -name finished.txt | wc -l)" = 9
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/sharpstep-gs-phys-shard-0/cache XDG_CONFIG_HOME=/tmp/sharpstep-gs-phys-shard-0/config XDG_DATA_HOME=/tmp/sharpstep-gs-phys-shard-0/data XDG_STATE_HOME=/tmp/sharpstep-gs-phys-shard-0/state WARP_CACHE_PATH=/tmp/sharpstep-gs-phys-shard-0/warp
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
for route in fork-01-positive fork-02-negative fork-03-hold; do
  for dose in base d20 d100 d200 positive; do
    folder="cases/$route-$dose"
    if test -f "$folder/finished.txt"; then continue; fi
    mkdir -p "$folder"
    date -u --iso-8601=seconds > "$folder/start-utc.txt"
    taskset -c 8,9 "$py" -Bu pilot.py --source "$route" --dose "$dose" > "$folder/physical.log" 2>&1
    date -u --iso-8601=seconds > "$folder/finished.txt"
  done
done
