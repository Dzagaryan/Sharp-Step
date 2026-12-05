set -eu
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while [ "$(find scores/long -name '*.json' 2>/dev/null | wc -l)" -lt 144 ]; do
  if test -f test.log && rg -q 'Traceback|RuntimeError:' test.log; then exit 2; fi
  sleep 2
done
"$py" -B aggregate.py long > test-summary.log
while [ "$(find mechanism -name '*.json' 2>/dev/null | wc -l)" -lt 24 ]; do
  if rg -q 'Traceback|RuntimeError:' mechanism.log; then exit 3; fi
  sleep 2
done
"$py" -B physical_runtime.py > runtime.log 2>&1
