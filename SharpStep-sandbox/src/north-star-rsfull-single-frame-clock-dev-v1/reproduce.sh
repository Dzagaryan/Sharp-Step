#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
sha256sum --quiet -c scoring.sha256
sha256sum --quiet -c physical.sha256
python3 -B audits.py --repeat
taskset -c 30 "$py" -B score_clock.py | cmp results.json -
python3 -B report.py | cmp README.md -
sha256sum --quiet -c completed.sha256
echo "Проверены все исходные физические префиксы, вмешательства и квалифицированные интервалы."
