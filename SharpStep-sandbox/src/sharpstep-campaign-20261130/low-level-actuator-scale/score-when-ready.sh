set -eu
py=../../../cache/jeplo-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/sharp-actuator-scale-mpl
until [ -f validation/repeat/validation-001-policy/done ] && [ "$(find validation/captures -name done 2>/dev/null | wc -l)" -eq 48 ];do sleep 4;done
taskset -c 11 "$py" -Bu bank.py validation > bank-validation.log 2>&1
until [ -f models/174.joblib ] && rg -q '174 trained' train-174.log;do sleep 4;done
taskset -c 11 "$py" -Bu study.py validation > validation.log 2>&1
date -u +%FT%TZ > frozen-utc.txt
until [ -f test/repeat/test-001-policy/done ] && [ "$(find test/captures -name done 2>/dev/null | wc -l)" -eq 96 ];do sleep 4;done
taskset -c 11 "$py" -Bu bank.py test > bank-test.log 2>&1
taskset -c 11 "$py" -Bu study.py test > test.log 2>&1
taskset -c 11 "$py" -Bu verify.py > verify.log 2>&1
taskset -c 11 "$py" -Bu imaging.py > image-check.log 2>&1
