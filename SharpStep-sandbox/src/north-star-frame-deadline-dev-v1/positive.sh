#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c sensitivity.sha256
folder=cases/119-positive
mkdir -p "$folder"
if [[ -f "$folder/end.txt" ]];then exit 0;fi
if [[ -f "$folder/start.txt" ]];then exit 2;fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/sharpstep-gs-phys-shard-3/cache XDG_CONFIG_HOME=/tmp/sharpstep-gs-phys-shard-3/config XDG_DATA_HOME=/tmp/sharpstep-gs-phys-shard-3/data XDG_STATE_HOME=/tmp/sharpstep-gs-phys-shard-3/state WARP_CACHE_PATH=/tmp/sharpstep-gs-phys-shard-3/warp
date -u --iso-8601=seconds > "$folder/start.txt"
taskset -c 24,25 /home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -Bu positive.py > "$folder/runtime.log" 2>&1
date -u --iso-8601=seconds > "$folder/end.txt"
