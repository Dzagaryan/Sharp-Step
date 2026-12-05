set -eu
py=../../../cache/jeplo-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for setname in old18 old36; do taskset -c 11 "$py" -Bu bank.py "$setname" > "bank-$setname.log" 2>&1;done
for size in 18 54;do taskset -c 11 "$py" -Bu fit.py "$size" > "train-$size.log" 2>&1;done
