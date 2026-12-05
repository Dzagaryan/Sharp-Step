#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 9<../north-star-window-live-v1/station.lock
flock -x 9
test "$(find cases -name finished.txt | wc -l)" = 32
for f in registration integration scoring; do sha256sum --quiet -c "$f.sha256"; done
py=/home/robotics/controlr-rsi-repro/venv/bin/python
temp=$(mktemp -d /tmp/ss-switch-post.XXXXXXXX)
echo "$temp" >repeated-directory.txt
(
 "$py" score.py --out "$temp/scores" --cpus 12,14,16,18
 "$py" summarize_post.py --scores "$temp/scores" --out "$temp"
 python3 report.py --out "$temp"
) >repeated.log 2>&1 & pid=$!
"$py" score.py --cpus 0,2,4,6
"$py" summarize_post.py
python3 report.py
wait "$pid"
diff -qr scores "$temp/scores"
for f in results.json README.md;do cmp "$f" "$temp/$f";done
python3 archive.py
sha256sum --quiet -c cases-records.sha256
sha256sum scores/*.json > scores.sha256
sha256sum results.json README.md > repeated-result.sha256
sha256sum registration.sha256 integration.sha256 scoring.sha256 cases-records.sha256 scores.sha256 repeated-result.sha256 verify.sh registered-utc.txt frozen-live-utc.txt > completed.sha256
sha256sum --quiet -c completed.sha256
sha256sum completed.sha256
