#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
stand=$(cd "$run/../.." && pwd)
docker run --rm --init --pull=never --network=none --gpus device=0 --shm-size=1g \
  --name "sharpstep-restoration-render-${run##*.}" \
  --env PYTHONPATH=/study --env OPENBLAS_NUM_THREADS=1 \
  --mount "type=bind,source=$stand,target=/study,readonly" \
  --mount "type=bind,source=$run,target=/results" \
  --entrypoint /isaac-sim/python.sh isaac-lab-base-humanoids-1000-b55f8890:latest \
  -B -u /study/restoration/render_dataset.py --protocol /study/restoration/protocol.json \
  --input /study/runs/go2-precision-exposure.pgvGdKu5/recordings --output /results/dataset \
  > "$run/render.log" 2>&1
rg 'Rendered|Saved' "$run/render.log"
