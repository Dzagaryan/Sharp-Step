#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin=${STUDY_PYTHON:-python3}
for step in grid deep rgb; do "$python_bin" "$step.py"; done
/usr/bin/python3 report.py
/usr/bin/python3 -m zipfile -c paired.zip grid.json grid-frames.csv deep.json deep-frames.csv
/usr/bin/python3 pose_table.py
mkdir -p ../../exports
cp report.pdf ../../exports/SharpStep-Go2-траектория-и-rolling-shutter.pdf
cp table.pdf ../../exports/SharpStep-Go2-прогноз-траектории-датчики-и-команды.pdf
