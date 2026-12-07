#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 || "$1" == -* ]]; then
    printf 'Usage: %s LOCAL_IMAGE h1|go2 [VX_M_S [SEED]]\n' "$0" >&2
    exit 2
fi

sandbox_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
model=$2
case "$model" in
    h1) usd=h1_minimal.usd ;;
    go2) usd=go2.usd ;;
    *) printf 'Unknown robot model %s\n' "$model" >&2; exit 2 ;;
esac
assets_dir="$sandbox_dir/assets/$model"
(cd -- "$assets_dir" && sha256sum --quiet -c SHA256SUMS)

docker_local() {
    env -u DOCKER_HOST -u DOCKER_CONTEXT docker --host unix:///var/run/docker.sock "$@"
}

image_id=$(docker_local image inspect --format '{{.Id}}' "$1")
mkdir -p -- "$sandbox_dir/runs" "$sandbox_dir/cache/warp"
run_dir=$(mktemp -d "$sandbox_dir/runs/$model.XXXXXXXX")
printf 'Результаты прогона в %s\n' "$run_dir"
printf '%s\n' "$image_id" > "$run_dir/image-id.txt"

if ! docker_local run --rm --pull=never --network=none --gpus device=0 --shm-size=512m \
    --env ACCEPT_EULA=Y --env NVIDIA_DRIVER_CAPABILITIES=all --env TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 \
    --env WARP_CACHE_PATH=/warp-cache \
    --mount "type=bind,source=$sandbox_dir/record_walk.py,target=/record_walk.py,readonly" \
    --mount "type=bind,source=$assets_dir,target=/assets,readonly" \
    --mount "type=bind,source=$sandbox_dir/cache/warp,target=/warp-cache" \
    --mount "type=bind,source=$run_dir,target=/results" \
    --entrypoint /usr/bin/timeout "$image_id" \
    --kill-after=10s 120s /isaac-sim/python.sh -B -u /record_walk.py --viz none --device cuda:0 \
    --model "$model" --robot "/assets/$usd" --checkpoint /assets/policy.pt --output /results/data \
    --vx "${3:-0.4}" --seed "${4:-42}" \
    > "$run_dir/isaac.log" 2>&1; then
    tail -50 "$run_dir/isaac.log" >&2
    exit 1
fi

python3 -B "$sandbox_dir/../SharpStep/baseline.py" "$run_dir/data/walk.jsonl" \
    --horizons-ms 20 40 60 100 > "$run_dir/baseline.json"
cat "$run_dir/baseline.json"
