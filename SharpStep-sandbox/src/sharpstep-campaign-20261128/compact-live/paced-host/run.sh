#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
cd "$root"
sha256sum -c compact-live/paced-host/protocol.sha256
for block in 1 2; do
    if test "$block" = 1; then readorder=(cat); else readorder=(tac); fi
    while read -r route mode; do
        out="$here/runs/$block/$route/$mode"
        if test -f "$out/actor.json"; then continue; fi
        mkdir -p "$out"
        taskset -c 2 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$py" -B "$here/replay.py" "$route" "$mode" "$block" > "$out/console.log" 2>&1
    done < <("${readorder[@]}" "$here/../order.tsv")
done
