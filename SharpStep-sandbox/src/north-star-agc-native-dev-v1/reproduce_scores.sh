#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
sha256sum -c registration.sha256
sha256sum -c collector.sha256
sha256sum -c scoring.sha256
sha256sum --quiet -c cases.sha256
out=${1:-$(mktemp -d)}
mkdir -p "$out/scores"
"$py" analyze.py --out "$out/scores" --cpus "${AUDIT_CPUS:-23,25,27,29}"
taskset -c 24 "$py" summarize_native.py --out "$out"
if [ -f cross_native.py ];then taskset -c 24 "$py" cross_native.py --out "$out";cmp cross-native.json "$out/cross-native.json";fi
taskset -c 24 "$py" report_native.py --out "$out"
diff -qr scores "$out/scores"
cmp results.json "$out/results.json"
cmp README.md "$out/README.md"
