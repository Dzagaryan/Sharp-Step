#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
stand=$(cd "$run/../.." && pwd)
label=$1
shift
assets="$stand/assets/go2-rough"
(cd "$assets" && sha256sum --quiet -c SHA256SUMS)
docker run --rm --init --pull=never --network=none --gpus device=0 --shm-size=512m \
  --name "sharpstep-drift-$label-${run##*.}" \
  --env ACCEPT_EULA=Y --env NVIDIA_DRIVER_CAPABILITIES=all --env TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 \
  --env WARP_CACHE_PATH=/warp-cache \
  --mount "type=bind,source=$assets,target=/offline-assets/Isaac,readonly" \
  --mount "type=bind,source=$stand/cache/warp,target=/warp-cache" \
  --mount "type=bind,source=$run,target=/results" \
  --entrypoint /usr/bin/timeout isaac-lab-base-humanoids-1000-b55f8890:latest \
  --kill-after=10s 240s /isaac-sim/python.sh -B -u /results/check_drift.py --viz none --device cuda:0 \
  --kit_args '--/persistent/isaac/asset_root/default=/offline-assets' \
  --robot /offline-assets/Isaac/go2.usd --checkpoint /offline-assets/Isaac/policy.pt \
  --output "/results/$label" --vx .9 "$@" > "$run/$label.log" 2>&1
if test -s "$run/$label-error.txt"; then cat "$run/$label-error.txt"; exit 1; fi
test -s "$run/$label/metadata.json" || { tail -35 "$run/$label.log"; exit 1; }
rg 'seed=.*y_end' "$run/$label.log"
