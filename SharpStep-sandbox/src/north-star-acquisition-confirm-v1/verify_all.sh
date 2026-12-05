#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
python3 - <<'PY'
import json
from pathlib import Path
from time import sleep
root=Path('.')
d=json.loads((root/'design.json').read_text())
cases=[root/'cases'/'-'.join(row) for row in d['order']]
while True:
    failed=[p.name for p in cases if (p/'failed.txt').is_file()]
    if failed:
        raise RuntimeError(f'Native acquisition failed in {failed}')
    if all((p/'finished.txt').is_file() for p in cases):
        break
    sleep(5)
PY
sha256sum --quiet -c scoring.sha256
"$py" score.py cases > score-cases.log 2>&1
"$py" score.py summary > score-summary.log 2>&1
python3 archive.py > archive.log 2>&1
sha256sum --quiet -c cases-records.sha256
sha256sum --quiet -c clock-records.sha256
./reproduce.sh > repeated.log 2>&1
