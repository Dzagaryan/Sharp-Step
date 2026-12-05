#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
cd "$root"
sha256sum -c compact-live/paced-refine/protocol.sha256
index=0
while read -r route mode; do
    if (( index % 2 == 0 )); then policies=(First Revise); else policies=(Revise First); fi
    for pol in "${policies[@]}"; do
        out="$here/runs/$pol/$route/$mode"
        if test -f "$out/actor.json"; then continue; fi
        mkdir -p "$out"
        taskset -c 2 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$py" -B "$here/runner.py" "$route" "$mode" "$pol" > "$out/console.log" 2>&1
    done
    index=$((index+1))
done < "$here/../order.tsv"
