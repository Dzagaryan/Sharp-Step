set -eu
py=../../../cache/jeplo-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/sharp-actuator-scale-mpl
until [ -f test/image-check.json ];do sleep 4;done
taskset -c 11 "$py" -Bu prefix_observer.py > prefix.log 2>&1
taskset -c 11 "$py" -Bu figures.py > figures.log 2>&1
