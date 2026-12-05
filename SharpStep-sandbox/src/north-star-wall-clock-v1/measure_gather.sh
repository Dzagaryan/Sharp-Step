#!/usr/bin/env bash
set -eu
run=$(cd "$(dirname "$0")" && pwd)
stand=$(cd "$run/../.." && pwd)
key=$1
cpus=$2
shift 2
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/sharpstep-gs-phys-shard-0/cache XDG_CONFIG_HOME=/tmp/sharpstep-gs-phys-shard-0/config XDG_DATA_HOME=/tmp/sharpstep-gs-phys-shard-0/data XDG_STATE_HOME=/tmp/sharpstep-gs-phys-shard-0/state WARP_CACHE_PATH=/tmp/sharpstep-gs-phys-shard-0/warp
if test -e "$run/$key/vision/wall-clock.json"; then exit 0; fi
mkdir -p "$run/$key"
printf '%s\n' "cpus=$cpus" "raster_cpus=${SHARPSTEP_RENDER_CPUS:-process affinity}" "finisher_cpu=${SHARPSTEP_FINISH_CPU:-process affinity}" "arguments=$*" "load_before=$(cat /proc/loadavg)" > "$run/$key/conditions.txt"
sha256sum "$stand/control_gs/paced_servo.py" "$stand/control_gs/concurrent_camera.py" "$stand/control_gs/motions_isaac.py" "$run/scene_avx2_gather.cpp" "$run/gather_launcher.py" "$stand/runs/north-star-servo-dev-v1/design.json" >> "$run/$key/conditions.txt"
taskset -c "$cpus" /home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -B -u "$run/gather_launcher.py" --clip 01 --design "$stand/runs/north-star-servo-dev-v1/design.json" --output "$run/$key" "$@" > "$run/$key/run.log" 2>&1
printf '%s\n' "load_after=$(cat /proc/loadavg)" >> "$run/$key/conditions.txt"
