#!/usr/bin/env bash
set -eu
if [ "$#" -lt 2 ]; then
    echo "Usage: run_single_sim.sh ENTRYPOINT.py [arguments with absolute data/output paths]" >&2
    exit 2
fi
entry=$(realpath "$1")
shift
python_path=${SHARPSTEP_ISAAC_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}
scratch=$(mktemp -d /tmp/sharpstep-vision-run-XXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export WARP_CACHE_PATH="$scratch/warp" XDG_CACHE_HOME="$scratch/cache" XDG_CONFIG_HOME="$scratch/config" XDG_STATE_HOME="$scratch/state" XDG_DATA_HOME="$scratch/data"
cd "$scratch"
"$python_path" -B -u "$entry" "$@"
