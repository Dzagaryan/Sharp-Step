set -eu
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
for profile in 6e 4p 3p; do
  while [ ! -f "runtime/outcomes-$profile.json" ] || [ ! -f "runtime/clocks/val-rgb-adaptive-$profile-b2.json" ]; do sleep 2; done
  sleep 4
  METRIC_CPU=7 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -B runtime/adaptive_outcomes.py "$profile" >"runtime/adaptive-outcomes-$profile.log" 2>&1
done
