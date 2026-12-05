#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
stand=$(cd "$run/../.." && pwd)
mode=$1
cache="$stand/cache/go2-corrected-gui.3hI1hRpk"
gui_dir=$(mktemp -d "$stand/runs/go2-precise-gui.XXXXXXXX")
gui_name="sharpstep-${gui_dir##*/}"
new_cache="$stand/cache/go2-precise-gui.${gui_dir##*.}"
mkdir -p "$new_cache/DerivedDataCache"
printf '%s\n' "$gui_name" "$gui_dir"
cp "$run/preview.py" "$run/line_control.py" "$gui_dir/"
cp -a "$cache/nv_shadercache" "$new_cache/nv_shadercache"
for file in "$cache/DerivedDataCache"/*.dat "$cache/DerivedDataCache"/largecachedata_* "$cache/DerivedDataCache"/smallcachedata_*; do
  if test -f "$file"; then cp -a "$file" "$new_cache/DerivedDataCache/"; fi
done
auth_file=$(mktemp /tmp/sharpstep-isaac-xauth.XXXXXXXX)
trap 'unlink "$auth_file"' EXIT
chmod 600 "$auth_file"
xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$auth_file" nmerge -
assets="$stand/assets/go2-rough"
docker run --rm -d --init --pull=never --network=none --gpus device=0 --shm-size=1g \
 --name "$gui_name" --env "DISPLAY=$DISPLAY" --env XAUTHORITY=/run/isaac-xauth \
 --env ACCEPT_EULA=Y --env NVIDIA_DRIVER_CAPABILITIES=all --env TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 \
 --env WARP_CACHE_PATH=/warp-cache --mount 'type=bind,source=/tmp/.X11-unix,target=/tmp/.X11-unix,readonly' \
 --mount "type=bind,source=$auth_file,target=/run/isaac-xauth,readonly" \
 --mount "type=bind,source=$assets,target=/offline-assets/Isaac,readonly" \
 --mount "type=bind,source=$stand/cache/warp,target=/warp-cache" \
 --mount "type=bind,source=$new_cache/nv_shadercache,target=/isaac-sim/kit/cache/nv_shadercache" \
 --mount "type=bind,source=$new_cache/DerivedDataCache,target=/isaac-sim/kit/cache/DerivedDataCache" \
 --mount "type=bind,source=$gui_dir,target=/results" \
 --mount "type=bind,source=$gui_dir/preview.py,target=/walk-preview.py,readonly" \
 --mount "type=bind,source=$gui_dir/line_control.py,target=/line_control.py,readonly" \
 --entrypoint /isaac-sim/python.sh isaac-lab-base-humanoids-1000-b55f8890:latest \
 -B -u /walk-preview.py --viz kit --device cuda:0 \
 --kit_args '--/log/file=/results/isaac-gui.log --/persistent/isaac/asset_root/default=/offline-assets --/app/window/title=SharpStep-Go2-Precision' \
 --policy rough --model go2 --robot /offline-assets/Isaac/go2.usd --checkpoint /offline-assets/Isaac/policy.pt \
 --output /results/data --vx .9 --seed 42 --line-mode "$mode"
printf '%s\n' "$gui_name" > "$gui_dir/container-name.txt"
printf '%s\n' "$gui_dir" > "$run/visible-run.txt"
