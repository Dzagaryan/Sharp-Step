#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 8<../north-star-window-live-v1/station.lock
flock -x 8
py="/home/robotics/controlr-rsi-repro/venv/bin/python"
for f in registration collector scoring presentation; do sha256sum --quiet -c "$f.sha256"; done
out=$(mktemp -d /tmp/sharpstep-chroma-independent.XXXXXXXX)
printf '%s\n' "$out" > repeated-directory.txt
(
  "$py" score_fixed.py cases --out "$out" --cpus 12,14,16,18
  taskset -c 12 "$py" score_fixed.py summary --out "$out"
  taskset -c 14 "$py" doses.py --out "$out"
  taskset -c 16 "$py" confirmation.py --out "$out"
) > repeated.log 2>&1 &
repeat_pid=$!
"$py" score_fixed.py cases --cpus 0,2,4,6
taskset -c 0 "$py" score_fixed.py summary
taskset -c 2 "$py" doses.py
taskset -c 4 "$py" confirmation.py
python3 report.py
python3 archive.py
sha256sum --quiet -c cases-records.sha256
sha256sum --quiet -c clock-records.sha256
wait "$repeat_pid"
diff -qr scores "$out/scores"
for name in results doses confirmation; do cmp "$name.json" "$out/$name.json"; done
sha256sum scores/*.json > scores.sha256
sha256sum results.json doses.json confirmation.json > repeated-result.sha256
sha256sum registration.sha256 collector.sha256 scoring.sha256 presentation.sha256 cases-records.sha256 clock-records.sha256 scores.sha256 repeated-result.sha256 results.json doses.json confirmation.json README.md reproduce.sh verify.sh > completed.sha256
sha256sum --quiet -c completed.sha256
