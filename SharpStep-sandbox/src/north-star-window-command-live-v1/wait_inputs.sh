#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
while [[ "$(find cases -name finished.txt -o -name failed.txt | wc -l)" -lt 60 ]]; do sleep 6; done
sha256sum --quiet -c input-audit-freeze.sha256
exec env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 27 /home/robotics/controlr-rsi-repro/venv/bin/python -u input_audit.py
