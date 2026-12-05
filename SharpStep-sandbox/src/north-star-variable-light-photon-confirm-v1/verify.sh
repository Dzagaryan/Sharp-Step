#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -pc 23,25,27,29,31 "$$" > /dev/null
exec 9<../north-star-window-live-v1/station.lock
flock -x 9
test "$(find cases -name finished.txt | wc -l)" = 72
test "$(find clock -name finished.txt | wc -l)" = 144
flock -u 9
taskset -pc 23,25,27,29,31 "$$" > /dev/null
exec 9<&-
date -u +%FT%TZ > station-released-utc.txt
for f in registration collector integration scoring; do sha256sum --quiet -c "$f.sha256"; done
py=/home/robotics/controlr-rsi-repro/venv/bin/python
temp=$(mktemp -d /tmp/ss-photon-confirm.XXXXXXXX)
echo "$temp" >repeated-directory.txt
(
 taskset -c 29 "$py" doses.py --out "$temp"
 "$py" score.py --out "$temp/scores" --cpus 29,31
 taskset -c 29 "$py" inference.py --scores "$temp/scores" --out "$temp"
 python3 report.py --out "$temp"
) >repeated.log 2>&1 & pid=$!
taskset -c 23 "$py" doses.py
"$py" score.py --cpus 23,25,27
taskset -c 23 "$py" inference.py
python3 report.py
wait "$pid"
diff -qr scores "$temp/scores"
for f in results.json doses.json README.md;do cmp "$f" "$temp/$f";done
python3 archive.py
for f in cases-records clock-records;do sha256sum --quiet -c "$f.sha256";done
sha256sum scores/*.json >scores.sha256
sha256sum results.json doses.json README.md >repeated-result.sha256
sha256sum registration.sha256 collector.sha256 integration.sha256 scoring.sha256 cases-records.sha256 clock-records.sha256 scores.sha256 repeated-result.sha256 verify.sh registered-utc.txt frozen-live-utc.txt >completed.sha256
sha256sum --quiet -c completed.sha256
sha256sum completed.sha256
