#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 OMNI_KIT_ACCEPT_EULA=YES
scratch=$(mktemp -d /tmp/sharpstep-go2-rs-native.XXXXXXXX)
export XDG_CONFIG_HOME="$scratch/config" XDG_DATA_HOME="$scratch/data" XDG_STATE_HOME="$scratch/state" XDG_CACHE_HOME="$scratch/cache" WARP_CACHE_PATH="$scratch/warp"
for branch in keep stop reverse push
do
    if test -f "native/$branch.npz"; then continue; fi
    log=$(mktemp "logs/$branch.XXXXXX")
    "${STUDY_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}" -Bu acquire.py "$branch" >"$log" 2>&1 || { tail -30 "$log"; exit 1; }
done
