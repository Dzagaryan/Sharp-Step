#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
sha256sum --quiet -c registered.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_bin=/home/robotics/controlr-rsi-repro/venv/bin/python
for seed in $(seq -w 1 12); do
  for branch in positive negative hold; do
    case_name="confirm-$seed-$branch"
    until test -s "../north-star-window-optics-v1/cases/$case_name.npz"; do sleep 2; done
  done
done
taskset -c 30,31 "$python_bin" - <<'PY'
from concurrent.futures import ProcessPoolExecutor
import bound
with ProcessPoolExecutor(max_workers=2) as pool:
    for _ in pool.map(bound.evaluate,bound.CASES): pass
bound.summarize()
print('finite complete',flush=True)
with ProcessPoolExecutor(max_workers=2) as pool:
    for _ in pool.map(bound.evaluate,bound.CASES[:3],(True,True,True)): pass
bound.summarize()
print('all complete',flush=True)
PY
