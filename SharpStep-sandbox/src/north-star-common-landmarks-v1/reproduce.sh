#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c early-registration.sha256
sha256sum --quiet -c sources.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
analysis_py="${SHARPSTEP_ANALYSIS_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}"
"$analysis_py" landmarks.py
"$analysis_py" early.py
"$analysis_py" report.py
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/sharpstep-mpl}"
plot_py="${SHARPSTEP_PLOT_PYTHON:-/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python}"
"$plot_py" plot.py
sha256sum --quiet -c completed.sha256
