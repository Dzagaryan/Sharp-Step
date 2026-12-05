#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# != 1 ]]; then
    echo 'Pass one output directory for the independent repeat.' >&2
    exit 2
fi
out=$(realpath -m "$1")
if [[ "$out" == "$PWD" ]]; then
    echo 'Use a separate directory for new wall clocks.' >&2
    exit 2
fi
mkdir -p "$out"
py=${SHARPSTEP_PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
taskset -c 24,26,28,31 "$py" -c 'import sys,runpy,pathlib,data; data.H=pathlib.Path(sys.argv[1]); runpy.run_path("qualify.py",run_name="__main__")' "$out"
taskset -c 24,26,28,31 "$py" verify_archives.py "$out/archive-check.json"
cmp equality.json "$out/equality.json"
cmp archive-check.json "$out/archive-check.json"
./launch_bench.sh "$out"
taskset -c 24 "$py" aggregate.py "$out" "$out/results.json"
