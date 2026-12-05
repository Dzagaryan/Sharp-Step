#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 || $# -gt 4 ]]; then
  printf 'Usage: %s RUN_DIRECTORY TEST_CLIP [image|imu|full] [--pace]\n' "$0" >&2
  exit 2
fi
code=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
run=$(cd "$1" && pwd)
clip=$2
mode=${3:-full}
pace=()
if [[ $# -eq 4 ]]; then
  [[ $4 == --pace ]]
  pace=(--pace)
fi
clip_pattern='^[0-9]+-(baseline|lateral_pi)-[0-9]+$'
[[ $clip =~ $clip_pattern && $mode =~ ^(image|imu|full)$ ]]
dataset="$run/dataset/$clip.npz"
read -r width height fps < <(python3 - "$run/dataset/manifest.json" <<'PY'
import json
from pathlib import Path
import sys
config = json.loads(Path(sys.argv[1]).read_text())["protocol"]
print(config["width"], config["height"], config["video_fps"])
PY
)
output=$(mktemp -d "$run/stream-$mode.XXXXXXXX")
printf '%s\n' "$output"
python_env="$code/../cache/jeplo-venv/bin/python"
for name in degraded target; do
  "$python_env" -B - "$dataset" "$name" <<'PY' |     ffmpeg -hide_banner -loglevel error -f rawvideo -pixel_format rgb24 -video_size "${width}x${height}" -framerate "$fps" -i - \
      -an -c:v libx264 -pix_fmt yuv420p -crf 12 -movflags +faststart "$output/$name.mp4"
import sys
import numpy as np
with np.load(sys.argv[1], allow_pickle=False) as clip:
    sys.stdout.buffer.write(clip[sys.argv[2]].tobytes())
PY
done
ffmpeg -hide_banner -loglevel error -i "$output/degraded.mp4" -f rawvideo -pix_fmt rgb24 - |   docker run -i --rm --init --pull=never --network=none --gpus device=0 --shm-size=1g \
    --mount "type=bind,source=$code,target=/restoration,readonly" \
    --mount "type=bind,source=$run,target=/results,readonly" \
    --mount "type=bind,source=$output,target=/output" \
    --entrypoint /isaac-sim/python.sh isaac-lab-base-humanoids-1000-b55f8890:latest \
    -B -u /restoration/restore_stream.py --checkpoint "/results/models/$mode.pt" \
    --telemetry "/results/dataset/$clip.npz" --metrics /output/speed.json \
    --width "$width" --height "$height" --fps "$fps" "${pace[@]}" |   ffmpeg -hide_banner -loglevel error -f rawvideo -pixel_format rgb24 -video_size "${width}x${height}" -framerate "$fps" -i - \
    -an -c:v libx264 -pix_fmt yuv420p -crf 12 -movflags +faststart "$output/restored.mp4"
ffmpeg -hide_banner -loglevel error -i "$output/degraded.mp4" -i "$output/restored.mp4" -i "$output/target.mp4" \
  -filter_complex "[0:v]scale=384:216,pad=384:244:0:28:color=0x14191f,drawtext=text='Degraded':fontcolor=white:fontsize=17:x=12:y=5[a];[1:v]scale=384:216,pad=384:244:0:28:color=0x14191f,drawtext=text='Restored':fontcolor=white:fontsize=17:x=12:y=5[b];[2:v]scale=384:216,pad=384:244:0:28:color=0x14191f,drawtext=text='Clean target':fontcolor=white:fontsize=17:x=12:y=5[c];[a][b][c]hstack=inputs=3" \
  -an -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart "$output/restoration-comparison.mp4"
cat "$output/speed.json"
