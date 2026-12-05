#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c implementation.sha256
sha256sum --quiet -c analysis.sha256
sha256sum --quiet -c physical.sha256
python3 -B audits.py assignments --repeat
taskset -c 30 "$py" -B analysis.py > "$scratch/results.json"
cmp results.json "$scratch/results.json"
python3 -B report.py > "$scratch/README.md"
cmp README.md "$scratch/README.md"
sha256sum --quiet -c completed.sha256
echo "Перепроверены 80 физических архивов, 20 фаз, обе шины RGB и 12D."
