set -eu
while [ ! -f dev/repeat/dev-001-policy/done ] || [ "$(find dev/captures -name done | wc -l)" -ne 36 ]; do sleep 3; done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 18 ../../../cache/jeplo-venv/bin/python -Bu evaluate.py dev > dev-score.log &
scorer=$!
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 20 ../../../cache/jeplo-venv/bin/python -Bu replay.py dev > dev-replay.log
wait "$scorer"
