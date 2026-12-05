#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec 9>acquisition.lock
flock -n 9
sha256sum --quiet -c registration-v2.sha256
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/sharpstep-gs-phys-shard-0/cache XDG_CONFIG_HOME=/tmp/sharpstep-gs-phys-shard-0/config XDG_DATA_HOME=/tmp/sharpstep-gs-phys-shard-0/data XDG_STATE_HOME=/tmp/sharpstep-gs-phys-shard-0/state WARP_CACHE_PATH=/tmp/sharpstep-gs-phys-shard-0/warp
export SHARPSTEP_RENDER_CPUS=0,2,4,6,12,14 SHARPSTEP_FINISH_CPU=10 SHARPSTEP_PHOTON_TILE_MODE=parallel SHARPSTEP_PHOTON_READ_CPU=22 SHARPSTEP_PHOTON_SHOT_CPUS=16,17,18,19,20,21
while read -r clip branch rule; do
    folder=cases-v2/$clip-$rule
    if [[ -f "$folder/finished.txt" ]]; then continue; fi
    mkdir -p "$folder"
    if [[ -f "$folder/started.txt" ]]; then exit 2; fi
    date -u --iso-8601=seconds > "$folder/started.txt"
    SHARPSTEP_FORK_REQUEST="$branch" SHARPSTEP_SLOT_RULE="$rule" taskset -c 8,9 /home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -B -u run_case_v2.py --design ../north-star-preview-forks-v1/design.json --clip "$clip" --output "$folder" --capture motion_s --restoration photon_s --light 1000 --subframes 24 --grace-ms 3 > "$folder/run.log" 2>&1
    python3 verify_schedule.py "$folder" "$branch" "$rule"
    date -u --iso-8601=seconds > "$folder/finished.txt"
done <<'ORDER'
fork-01 positive fixed
fork-01 positive grid
fork-01 positive command
fork-02 negative grid
fork-02 negative command
fork-02 negative fixed
fork-03 hold command
fork-03 hold fixed
fork-03 hold grid
ORDER
