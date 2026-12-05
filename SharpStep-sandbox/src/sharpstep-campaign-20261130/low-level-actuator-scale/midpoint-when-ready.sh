set -eu
py=../../../cache/jeplo-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
until [ -f frozen.json ];do sleep 2;done
taskset -c 18 "$py" -Bu mid_audit.py validation > midpoint-val.log 2>&1
date -u +%FT%TZ > midpoint-frozen-utc.txt
until [ -f test/results.json ];do sleep 2;done
taskset -c 18 "$py" -Bu mid_audit.py test > midpoint-test.log 2>&1
