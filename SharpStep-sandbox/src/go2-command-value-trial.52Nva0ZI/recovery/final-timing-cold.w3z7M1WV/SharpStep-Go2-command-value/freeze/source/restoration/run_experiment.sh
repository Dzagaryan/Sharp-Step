#!/usr/bin/env bash
set -euo pipefail
code=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
stand=$(cd "$code/.." && pwd)
image=$(docker image inspect --format '{{.Id}}' isaac-lab-base-humanoids-1000-b55f8890:latest)
run=$(mktemp -d "$stand/runs/go2-restoration.XXXXXXXX")
printf '%s\n' "$run"
printf '%s\n' "$image" > "$run/image-id.txt"
common=(
  --rm --init --pull=never --network=none --gpus device=0 --shm-size=1g
  --env OPENBLAS_NUM_THREADS=1 --env PYTHONPATH=/study
  --mount "type=bind,source=$stand,target=/study,readonly"
  --mount "type=bind,source=$run,target=/results"
  --entrypoint /isaac-sim/python.sh "$image"
)
docker run "${common[@]}" -B -u /study/restoration/render_dataset.py \
  --protocol /study/restoration/protocol.json \
  --input /study/runs/go2-precision-exposure.pgvGdKu5/recordings --output /results/dataset \
  2>&1 | tee "$run/render.log"
docker run "${common[@]}" -B -u /study/restoration/train.py \
  --data /results/dataset --output /results/models 2>&1 | tee "$run/train.log"
bash "$code/run_stream.sh" "$run" 7106-lateral_pi-0 full --pace
