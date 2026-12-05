#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
sha256sum -c registration.sha256 > /dev/null
case_dir=cases/fork-03-hold-positive
mkdir -p "$case_dir"
test ! -e "$case_dir/finished.txt"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/sharpstep-gs-phys-shard-0/cache XDG_CONFIG_HOME=/tmp/sharpstep-gs-phys-shard-0/config XDG_DATA_HOME=/tmp/sharpstep-gs-phys-shard-0/data XDG_STATE_HOME=/tmp/sharpstep-gs-phys-shard-0/state WARP_CACHE_PATH=/tmp/sharpstep-gs-phys-shard-0/warp
date -u --iso-8601=seconds > "$case_dir/start-utc.txt"
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
taskset -c 24,25 "$py" -Bu diagnostic.py --source fork-03-hold --dose positive > "$case_dir/physical.log" 2>&1
date -u --iso-8601=seconds > "$case_dir/finished.txt"
taskset -c 24,25 "$py" -B diagnostic.py --score
