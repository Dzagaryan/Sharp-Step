#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
for k in registration implementation scoring cases;do sha256sum --quiet -c "$k.sha256";done
out=${1:-$(mktemp -d)}
steps=(pilot)
if python3 -c 'import json,sys;sys.exit(0 if json.load(open("pilot-gate.json"))["passed"] else 1)';then steps+=(prospective);fi
for s in "${steps[@]}"; do
 "$py" collect_scores.py "$s" --cpus "${AUDIT_CPUS:-23,25}" --out "$out"
 "$py" summarize.py "$s" --out "$out"
 "$py" binding.py "$s" --out "$out"
 for f in "$s-bind"*json "$s"-results.json "$s"-gate.json;do cmp "$f" "$out/$f";done
done
diff -qr scores "$out/scores"
diff -qr static "$out/static"
cmp README.md "$out/README.md"
cmp TIMING.md "$out/TIMING.md"
