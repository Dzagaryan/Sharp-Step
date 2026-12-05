set -eu
while [ ! -f val.log ] || [ "$(wc -l < val.log)" -lt 4 ]; do sleep 2; done
taskset -c 18 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/sharp-cfa-mpl ../../../cache/jeplo-venv/bin/python -B head.py > selection.log 2>&1
