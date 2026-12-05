#!/usr/bin/env bash
set -euo pipefail

timing=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
trial=$(dirname -- "$timing")
stand=$(cd -- "$trial/../.." && pwd -P)
cd -- "$stand"
exec > "$timing/run.log" 2>&1

for pid in "$@"; do
    if [[ -r "/proc/$pid/stat" ]]; then
        token=$(awk '{print $22}' "/proc/$pid/stat")
        printf 'Waiting for study or archive verification process %s (%s)\n' "$pid" "$token"
        while [[ -r "/proc/$pid/stat" ]] && [[ "$(awk '{print $22}' "/proc/$pid/stat" 2>/dev/null)" == "$token" ]]; do
            sleep 15
        done
    fi
done

(cd "$timing" && sha256sum --quiet -c implementation.sha256)
(cd "$trial/freeze" && sha256sum --quiet -c SHA256SUMS)
test -s "$trial/results/latency-covered.json"
py="$stand/cache/jeplo-venv/bin/python"
if [[ ! -s "$timing/result.json" ]]; then
    image=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["sim_image_id"])' "$trial/freeze/provenance.json")
    nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv > "$timing/gpu-platform.csv"
    env -u DOCKER_HOST -u DOCKER_CONTEXT docker --host unix:///var/run/docker.sock run --rm --init --pull=never \
      --network=none --gpus device=0 --shm-size=1g --name "sharpstep-timing-sensitivity-$$" --user "$(id -u):$(id -g)" \
      -e PYTHONPATH=/freeze/source:/freeze/source/restoration -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
      -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
      --mount "type=bind,source=$trial/freeze,target=/freeze,readonly" \
      --mount "type=bind,source=$trial/results/dataset,target=/dataset,readonly" \
      --mount "type=bind,source=$stand/runs,target=/recordings,readonly" \
      --mount "type=bind,source=$timing,target=/timing" \
      --entrypoint /isaac-sim/python.sh "$image" -B -u /timing/check_interleaved_timing.py \
      --freeze /freeze --plan /timing/plan.json --dataset /dataset --recordings /recordings --output /timing/result.json
fi
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$trial/freeze/source:$trial/freeze/source/restoration" \
    "$py" -B restoration/summarize_interleaved_timing.py --trial "$trial"
(cd "$timing/release" && sha256sum --quiet -c SHA256SUMS)
printf 'Alternating-order timing and supplemental release verified.\n'
