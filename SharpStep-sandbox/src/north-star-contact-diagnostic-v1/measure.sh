#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")" && pwd)
cd "$root"
sha256sum --quiet -c registration.sha256
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/sharpstep-gs-phys-shard-0/cache XDG_CONFIG_HOME=/tmp/sharpstep-gs-phys-shard-0/config XDG_DATA_HOME=/tmp/sharpstep-gs-phys-shard-0/data XDG_STATE_HOME=/tmp/sharpstep-gs-phys-shard-0/state WARP_CACHE_PATH=/tmp/sharpstep-gs-phys-shard-0/warp
export SHARPSTEP_RENDER_CPUS=0,2,4,6,12,14 SHARPSTEP_FINISH_CPU=10 SHARPSTEP_PHOTON_TILE_MODE=parallel
export SHARPSTEP_PHOTON_READ_CPU=22 SHARPSTEP_PHOTON_SHOT_CPUS=16,17,18,19,20,21
taskset -c 8,9 /home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -B -u diagnose.py --design ../north-star-sustained-discovery-v1/design.json --clip discovery-06 --output repetition --capture motion_s --restoration photon_s --light 1000 --subframes 24 --grace-ms 3 > run.log 2>&1
