#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"
runs="$(dirname "$here")"
destination="${1:-$(mktemp -d)}"
mkdir -p "$destination/runs"
scratch="$(realpath "$destination")/runs/replayed-post"
mkdir -p "$scratch"
while IFS= read -r -d '' pk; do
    [[ -e "$destination/runs/$(basename "$pk")" ]] || ln -s "$pk" "$destination/runs/$(basename "$pk")"
done < <(find "$runs" -mindepth 1 -maxdepth 1 -type d \( -name 'north-star-*' -o -name 'go2-*' \) -print0)
cp deep.py geometry_net.py repeat_jobs.py scoring.py aggregate.py check.py "$scratch/"
for m in registration deep-implementation geometry-implementation scoring sources; do sha256sum --quiet -c "$m.sha256"; done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
modelpy="${MODEL_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
statpy="${ANALYSIS_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
cd "$scratch"
for i in 0 1 2;do "$modelpy" deep.py "$((27+2*i))" "$i" 3 > "deep-$i.log" & done
jobs -p > tasks
while IFS= read -r pid; do wait "$pid"; done < tasks
for i in 0 1;do "$modelpy" geometry_net.py "$((23+2*i))" "$i" 2 > "geom-$i.log" & done
jobs -p > tasks
while IFS= read -r pid; do wait "$pid"; done < tasks
"$modelpy" geometry_net.py 25 0 1 --repeat
for i in 0 1;do "$modelpy" repeat_jobs.py "$((23+2*i))" "$i" 2 > "deep-repeat-$i.log" & done
jobs -p > tasks
while IFS= read -r pid; do wait "$pid"; done < tasks
"$statpy" scoring.py scores --deep --cpu 23
"$statpy" scoring.py repeat-scores --deep --rerendered --cpu 25
"$statpy" aggregate.py scores results.json
"$statpy" aggregate.py repeat-scores repeat-results.json
"$statpy" check.py
"$statpy" - "$here" <<'PY'
from pathlib import Path
import sys,json
old=Path(sys.argv[1])
total=json.loads(Path('results.json').read_text());signed=json.loads((old/'results.json').read_text())
for stage in ['board','natural']:
    total[stage].pop('timing');signed[stage].pop('timing')
assert total==signed
for p in Path('scores').glob('*.json'):
    x=json.loads(p.read_text());y=json.loads((old/p).read_text());x.pop('timing');y.pop('timing');assert x==y
assert (old/'verification.json').read_bytes()==Path('verification.json').read_bytes()
PY
