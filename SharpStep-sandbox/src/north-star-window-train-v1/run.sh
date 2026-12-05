#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$(realpath ../..)"
exec taskset -c 24-27 /home/robotics/controlr-rsi-repro/venv/bin/python -u build.py
