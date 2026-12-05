#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
while [[ $(find ../north-star-edge-confirm-v1/cases -mindepth 2 -maxdepth 2 -path '*/edge-confirm-*-S-stop/finished.txt' | wc -l) -lt 8 ]]; do sleep 6; done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 24-27 /home/robotics/controlr-rsi-repro/venv/bin/python -u replay.py
taskset -c 24 /home/robotics/controlr-rsi-repro/venv/bin/python compare.py
