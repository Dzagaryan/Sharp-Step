#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
out=${1:-$(mktemp -d)}
cpus=${AUDIT_CPUS:-23,24}
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c input-design.sha256
sha256sum --quiet -c code.sha256
sha256sum --quiet -c verification-code.sha256
sha256sum --quiet -c inputs.sha256
"$py" collect.py --cpus "$cpus" --out "$out"
for stage in pilot full; do
  extra=()
  if [[ $stage == pilot ]]; then extra+=(--pilot); fi
  "$py" score.py "${extra[@]}" --out "$out"
  "$py" report.py "${extra[@]}" --out "$out"
done
"$py" displacement.py --out "$out"
"$py" verify.py --out "$out" --write "$out/verification.json"
diff -qr records "$out/records"
for f in grid.json pilot.json results.json geometry-displacement.json verification.json README.md PILOT.md; do cmp "$f" "$out/$f"; done
