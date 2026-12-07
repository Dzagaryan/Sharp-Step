#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
workspace=$(cd -- "$here/../.." && pwd)
run_dir=${1:-"$workspace/projects/SharpStep-sandbox/runs/go2-trajectory-rs-20261207"}
exports_dir=${2:-"$workspace/exports"}
exports_dir=$(cd -- "$exports_dir" && pwd)
cd -- "$run_dir"
python_bin=${STUDY_PYTHON:-python3}
"$python_bin" "$here/measure_go2.py"
"$python_bin" "$here/read_grid.py"
cp tables/rs.csv "$here/rs.csv"
pdftocairo -f 2 -l 2 -svg "$exports_dir/SharpStep-Go2-траектория-и-rolling-shutter.pdf" "$here/old-page.svg"
/usr/bin/python3 "$here/brief_updated.py"
cp "$here/brief.pdf" "$exports_dir/SharpStep-Go2-частоты-траектория-и-коррекция-с-графиком.pdf"
