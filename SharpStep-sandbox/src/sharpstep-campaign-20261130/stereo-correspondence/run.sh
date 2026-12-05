#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p="${SHARPSTEP_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$p" acquire.py dev
"$p" vo.py dev
if [[ -f frozen.json ]]; then
    sha256sum -c freeze.sha256
else
    "$p" inference.py freeze
    sha256sum frozen.json frontend.py vo.py inference.py rigstudy.py acquire.py > freeze.sha256
    date -u +%FT%TZ > frozen-utc.txt
fi
"$p" inference.py dev
"$p" acquire.py fresh > fresh-acquisition.log 2>&1 &
acquisition_pid=$!
"$p" vo.py fresh
wait "$acquisition_pid"
"$p" inference.py fresh
"$p" alternatives.py dev
"$p" alternatives.py fresh
"$p" effects.py dev
"$p" effects.py fresh
"$p" verify.py
"$p" opened_case.py
MPLCONFIGDIR=/tmp/sharpstep-support-grid "$p" coverage_figure.py
"$p" paced.py
"$p" tables.py
