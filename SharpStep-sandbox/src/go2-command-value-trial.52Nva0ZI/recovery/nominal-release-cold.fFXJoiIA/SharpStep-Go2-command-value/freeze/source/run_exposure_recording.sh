#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 8 || "$1" == -* || ! "$2" =~ ^[a-z][a-z0-9-]*$ ]]; then
    printf 'Usage: %s LOCAL_IMAGE RUN_LABEL REPEATS_PER_PROFILE SEED [flat|rough] [flat|wave|uneven] [--include-control-state|--timed-maneuvers] [--command-delivery-ms=N]\n' "$0" >&2
    exit 2
fi
sandbox_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
assets_dir="$sandbox_dir/assets/go2"
policy=${5:-flat}
recorder_options=("${@:7}")
for option in "${recorder_options[@]}"; do
    case "$option" in
        --include-control-state|--timed-maneuvers|--command-delivery-ms=*) ;;
        *) printf 'Unknown recorder option %s\n' "$option" >&2; exit 2 ;;
    esac
done
case "$policy" in
    flat) ;;
    rough) assets_dir="$assets_dir-rough" ;;
    *) printf 'Unknown policy %s\n' "$policy" >&2; exit 2 ;;
esac
(cd -- "$assets_dir" && sha256sum --quiet -c SHA256SUMS)
docker_local() {
    env -u DOCKER_HOST -u DOCKER_CONTEXT docker --host unix:///var/run/docker.sock "$@"
}
image_id=$(docker_local image inspect --format '{{.Id}}' "$1")
mkdir -p "$sandbox_dir/runs" "$sandbox_dir/cache/warp"
run_dir=$(mktemp -d "$sandbox_dir/runs/exposure-$2.XXXXXXXX")
printf 'Запись в %s\n' "$run_dir"
printf '%s\n' "$image_id" > "$run_dir/image-id.txt"
cp "$assets_dir/SHA256SUMS" "$run_dir/inputs.sha256"

if ! docker_local run --rm --pull=never --network=none --gpus device=0 --shm-size=512m \
    --env ACCEPT_EULA=Y --env NVIDIA_DRIVER_CAPABILITIES=all --env TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 \
    --env WARP_CACHE_PATH=/warp-cache \
    --mount "type=bind,source=$sandbox_dir/record_exposure_runs.py,target=/record.py,readonly" \
    --mount "type=bind,source=$assets_dir,target=/assets,readonly" \
    --mount "type=bind,source=$sandbox_dir/cache/warp,target=/warp-cache" \
    --mount "type=bind,source=$run_dir,target=/results" \
    --entrypoint /usr/bin/timeout "$image_id" --kill-after=10s 240s \
    /isaac-sim/python.sh -B -u /record.py --viz none --device cuda:0 --assets /assets \
    --output /results/data --repeats "$3" --seed "$4" --policy "$policy" --surface "${6:-flat}" "${recorder_options[@]}" \
    > "$run_dir/isaac.log" 2>&1; then
    tail -50 "$run_dir/isaac.log" >&2
    exit 1
fi
rg 'Saved .* trajectories' "$run_dir/isaac.log"
