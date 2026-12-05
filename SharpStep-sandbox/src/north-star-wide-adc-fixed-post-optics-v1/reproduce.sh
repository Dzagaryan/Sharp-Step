#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
out=${1:-$(mktemp -d)}
for x in registration code inputs;do sha256sum --quiet -c "$x.sha256";done
"$py" collect.py --cpus "${AUDIT_CPUS:-23,25}" --out "$out"
"$py" summarize.py --out "$out"
"$py" verify.py --out "$out"
diff -qr records "$out/records"
for f in README.md results.json prefix.json pairs.json;do cmp "$f" "$out/$f";done
