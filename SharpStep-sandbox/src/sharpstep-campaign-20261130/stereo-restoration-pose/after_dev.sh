#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$p" after_dev.py
"$p" analyze.py freeze
sha256sum selection.json common.py stereo.py pose.py validate.py score.py analyze.py > freeze.sha256
date -u +%FT%TZ > frozen-utc.txt
"$p" analyze.py dev
"$p" score.py test
"$p" analyze.py test
