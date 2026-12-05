#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
exec 9>acquisition.lock
flock -n 9
sha256sum --quiet -c registration.sha256
(cd ../north-star-visual-stop-live-v1 && sha256sum --quiet -c lamp-optics-freeze.sha256)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/tmp/sharpstep-gs-phys-shard-0/cache XDG_CONFIG_HOME=/tmp/sharpstep-gs-phys-shard-0/config XDG_DATA_HOME=/tmp/sharpstep-gs-phys-shard-0/data XDG_STATE_HOME=/tmp/sharpstep-gs-phys-shard-0/state WARP_CACHE_PATH=/tmp/sharpstep-gs-phys-shard-0/warp
export SHARPSTEP_RENDER_CPUS=0,2,4,6,12,14 SHARPSTEP_FINISH_CPU=10 SHARPSTEP_PHOTON_TILE_MODE=parallel
export SHARPSTEP_PHOTON_READ_CPU=22 SHARPSTEP_PHOTON_SHOT_CPUS=16,17,18,19,20,21
while read -r route arm; do
  c="cases/$route-$arm"
  if test -f "$c/finished.txt"; then continue; fi
  test ! -e "$c/start-utc.txt"
  mkdir -p "$c"
  date -u --iso-8601=seconds > "$c/start-utc.txt"
  cat /proc/loadavg > "$c/load-before.txt"
  if ! taskset -c 8,9 /home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python -Bu run_live.py --route "$route" --arm "$arm" > "$c/physical.log" 2>&1; then
    date -u --iso-8601=seconds > "$c/failed.txt"
    exit 2
  fi
  for f in controller.json physics/trajectory.npz actual-actions.npz body-truth.npz vision/camera.json vision/camera.npz vision/centers.npz vision/motor-rgb.npz vision/poll-events.json vision/optical-ingress.json wall-clock.json wall-clock.npz; do test -f "$c/$f"; done
  cat /proc/loadavg > "$c/load-after.txt"
  date -u --iso-8601=seconds > "$c/finished.txt"
done < <(python3 -c 'import json;print("\n".join(" ".join(v) for v in json.load(open("design.json"))["live_order"]))')
