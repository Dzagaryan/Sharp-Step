#!/usr/bin/env bash
set -eu
run=$(cd "$(dirname "$0")" && pwd)
stand=$(cd "$run/../.." && pwd)
clip=$1
arm=$2
mode=$3
case "$mode" in serial|parallel) ;; *) exit 2 ;; esac
export SHARPSTEP_PHOTON_TILE_MODE=$mode
folder="$run/photon-tiles-$mode/$clip-$arm"
if test -f "$folder/vision/wall-clock.json"; then exit 0; fi
mkdir -p "$folder"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/sharpstep-gs-phys-shard-0/cache XDG_CONFIG_HOME=/tmp/sharpstep-gs-phys-shard-0/config XDG_DATA_HOME=/tmp/sharpstep-gs-phys-shard-0/data XDG_STATE_HOME=/tmp/sharpstep-gs-phys-shard-0/state WARP_CACHE_PATH=/tmp/sharpstep-gs-phys-shard-0/warp
export SHARPSTEP_RENDER_CPUS=0,2,4,6,12,14 SHARPSTEP_FINISH_CPU=10
printf '%s\n' "physics=8,9 / camera=0,2,4,6,12,14 / integration,photon emulation,restoration,RGB detector=10" "load_before=$(cat /proc/loadavg)" > "$folder/conditions.txt"
taskset -c 8,9 /home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -B -u "$run/tile_photon_launcher.py" --design "$stand/runs/north-star-live-confirm-v1/design.json" --clip "$clip" --output "$folder" --capture "${arm%-*}" --restoration "${arm#*-}" --light 1000 --subframes 24 --grace-ms 3 > "$folder/run.log" 2>&1
printf '%s\n' "load_after=$(cat /proc/loadavg)" >> "$folder/conditions.txt"
