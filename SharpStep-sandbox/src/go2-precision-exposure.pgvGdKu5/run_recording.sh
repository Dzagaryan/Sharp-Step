#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
stand=$(cd "$run/../.." && pwd)
assets="$stand/assets/go2-rough"
(cd "$assets" && sha256sum --quiet -c SHA256SUMS)
sha256sum --quiet -c "$run/prerecording.sha256"
image=$(cat "$run/image-id.txt")
docker run --rm --init --pull=never --network=none --gpus device=0 --shm-size=512m \
  --name "sharpstep-precision-exposure-${run##*.}" \
  --env ACCEPT_EULA=Y --env NVIDIA_DRIVER_CAPABILITIES=all --env TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 \
  --env WARP_CACHE_PATH=/warp-cache \
  --mount "type=bind,source=$assets,target=/offline-assets/Isaac,readonly" \
  --mount "type=bind,source=$stand/cache/warp,target=/warp-cache" \
  --mount "type=bind,source=$run,target=/results" \
  --entrypoint /usr/bin/timeout "$image" \
  --kill-after=10s 360s /isaac-sim/python.sh -B -u /results/record_precision.py --viz none --device cuda:0 \
  --kit_args '--/persistent/isaac/asset_root/default=/offline-assets' \
  --robot /offline-assets/Isaac/go2.usd --checkpoint /offline-assets/Isaac/policy.pt \
  --output /results/recordings > "$run/isaac.log" 2>&1
if test -s "$run/record-error.txt"; then cat "$run/record-error.txt"; exit 1; fi
rg 'Recorded seed' "$run/isaac.log"
